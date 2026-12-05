"""Fixed239 binary probability reference; no I/O, cohort selection or authority."""
from collections.abc import Mapping
import warnings

import numpy as np
from scipy.special import expit

SCHEMA_VERSION = "gx1_direction_probability_reference_v1"
SKLEARN_VERSION = "1.7.2"
PROBABILITY_CONDITION = "observed_nonzero_price_direction"
_CONFIG = {
    "penalty": "l2", "C": 1.0, "solver": "lbfgs", "tol": 1e-4,
    "max_iter": 500, "fit_intercept": True, "class_weight": None,
    "warm_start": False, "random_state": 20260911,
}


def _require(condition, reason):
    if not condition:
        raise RuntimeError("DIRECTION_PROBABILITY_REFERENCE_" + reason)


def fixed_direction_probability_config():
    return dict(_CONFIG)


def _matrix(value, *, width=None):
    _require(isinstance(value, np.ndarray) and value.dtype == np.float64
        and value.ndim == 2 and min(value.shape) > 0
        and value.flags.c_contiguous and np.isfinite(value).all(), "MATRIX")
    _require(width is None or value.shape[1] == width, "FEATURE_WIDTH")
    return value


def _labels(value, *, rows):
    _require(isinstance(value, np.ndarray) and value.ndim == 1
        and value.shape == (rows,) and np.issubdtype(value.dtype, np.integer)
        and np.isin(value, (0, 1)).all(), "BINARY_LABELS")
    return value.astype(np.int8, copy=False)


def _logits(value):
    _require(isinstance(value, np.ndarray) and value.dtype == np.float64
        and value.ndim == 1 and len(value) > 0 and np.isfinite(value).all(), "LOGITS")
    return value


def _classifier_type():
    import sklearn
    from sklearn.linear_model import LogisticRegression
    _require(sklearn.__version__ == SKLEARN_VERSION, "SKLEARN_VERSION")
    return LogisticRegression


def _require_classifier(model, *, width, config=None):
    _require(type(model) is _classifier_type(), "CLASSIFIER_TYPE")
    params = model.get_params(deep=False)
    if config is not None:
        canonical = (h4_linear_solver_config(H4_LINEAR_DESIGN), h4_linear_solver_config(H4_LINEAR_DESIGN_002))
        _require(type(config) is dict and any(config == candidate
            and all(type(config[k]) is type(candidate[k]) for k in candidate) for candidate in canonical),
            "CLASSIFIER_EXPLICIT_CONFIG")
    expected_config = _CONFIG if config is None else config
    _require(all(params.get(k) == v for k, v in expected_config.items())
        and params.get("dual") is False and params.get("intercept_scaling") == 1
        and params.get("n_jobs") is None and params.get("l1_ratio") is None
        and params.get("multi_class") == "deprecated", "CLASSIFIER_CONFIG")
    classes = getattr(model, "classes_", None)
    _require(isinstance(classes, np.ndarray) and np.array_equal(classes, [0, 1]), "CLASS_ORDER")
    coef, intercept = getattr(model, "coef_", None), getattr(model, "intercept_", None)
    iterations = getattr(model, "n_iter_", None)
    _require(isinstance(coef, np.ndarray) and coef.dtype == np.float64
        and coef.shape == (1, width) and np.isfinite(coef).all()
        and isinstance(intercept, np.ndarray) and intercept.dtype == np.float64
        and intercept.shape == (1,) and np.isfinite(intercept).all()
        and getattr(model, "n_features_in_", None) == width, "CLASSIFIER_STATE")
    _require(isinstance(iterations, np.ndarray) and iterations.shape == (1,)
        and np.issubdtype(iterations.dtype, np.integer)
        and 0 <= int(iterations[0]) <= expected_config["max_iter"], "ITERATIONS")
    return int(iterations[0])


def fit_direction_probability_reference(matrix, labels, *, split):
    """One fixed, unweighted fit on caller-selected own mature prefix rows."""
    _require(split == "train", "TRAIN_ONLY_FIT")
    x = _matrix(matrix)
    y = _labels(labels, rows=len(x))
    counts = np.bincount(y, minlength=2)
    _require(bool((counts > 0).all()), "BOTH_CLASSES_REQUIRED")
    model = _classifier_type()(**fixed_direction_probability_config())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(x, y)
    _require(not caught, "FIT_WARNING")
    n_iter = _require_classifier(model, width=x.shape[1])
    return {
        "schema_version": SCHEMA_VERSION + "_fit", "classifier": model,
        "library_version": SKLEARN_VERSION, "config": fixed_direction_probability_config(),
        "feature_width": int(x.shape[1]), "fit_rows": int(len(x)),
        "class_counts": {"down": int(counts[0]), "up": int(counts[1])},
        "class_order": (0, 1), "fit_partition": "train", "n_iter": n_iter,
        "probability_condition": PROBABILITY_CONDITION,
    }


def predict_direction_probability_reference(matrix, state):
    """One decision_function call; probabilities are conditional, not trade scores."""
    keys = {"schema_version", "classifier", "library_version", "config", "feature_width",
        "fit_rows", "class_counts", "class_order", "fit_partition", "n_iter",
        "probability_condition"}
    _require(isinstance(state, Mapping) and set(state) == keys
        and state["schema_version"] == SCHEMA_VERSION + "_fit"
        and state["library_version"] == SKLEARN_VERSION
        and state["config"] == fixed_direction_probability_config()
        and state["fit_partition"] == "train" and state["class_order"] == (0, 1)
        and state["probability_condition"] == PROBABILITY_CONDITION
        and type(state["feature_width"]) is int and state["feature_width"] > 0
        and type(state["fit_rows"]) is int and state["fit_rows"] > 1, "FIT_STATE")
    counts = state["class_counts"]
    _require(isinstance(counts, Mapping) and set(counts) == {"down", "up"}
        and all(type(v) is int and v > 0 for v in counts.values())
        and sum(counts.values()) == state["fit_rows"], "FIT_COUNTS")
    x = _matrix(matrix, width=state["feature_width"])
    model = state["classifier"]
    n_iter = _require_classifier(model, width=x.shape[1])
    _require(type(state["n_iter"]) is int and state["n_iter"] == n_iter, "ITERATION_STATE")
    z = _logits(model.decision_function(x))
    _require(z.shape == (len(x),), "LOGIT_ROWS")
    return {
        "logit_up": z, "probability_up": expit(z),
        "direction_class": (z > 0).astype(np.int8),
        "nullscore_rows": int(np.count_nonzero(z == 0)),
        "probability_condition": PROBABILITY_CONDITION,
    }


def direction_probability_metrics(labels, logit_up):
    """Unweighted row scores and fixed10-bin reliability; no baseline or fitting."""
    z = _logits(logit_up)
    y = _labels(labels, rows=len(z))
    p = expit(z)
    loss = np.logaddexp(0.0, z) - y * z
    brier = (p - y) ** 2
    _require(np.isfinite(loss).all() and (loss >= 0).all(), "SCORE_NONFINITE")
    predicted = z > 0
    up = y == 1
    tn, fp = int(np.sum(~up & ~predicted)), int(np.sum(~up & predicted))
    fn, tp = int(np.sum(up & ~predicted)), int(np.sum(up & predicted))
    down_n, up_n = tn + fp, tp + fn
    down_recall = tn / down_n if down_n else None
    up_recall = tp / up_n if up_n else None
    bins = np.minimum((p * 10).astype(np.int64), 9)
    reliability = []
    ece = 0.0
    for i in range(10):
        selected = bins == i
        count = int(np.sum(selected))
        mean_p = float(np.mean(p[selected])) if count else None
        fraction_up = float(np.mean(y[selected])) if count else None
        if count:
            ece += count / len(y) * abs(mean_p - fraction_up)
        reliability.append({"bin": i, "lower": i / 10, "upper": (i + 1) / 10,
            "right_inclusive": i == 9, "rows": count,
            "mean_probability_up": mean_p, "observed_up_fraction": fraction_up})
    return {
        "rows": len(y), "up_rows": up_n, "down_rows": down_n,
        "logloss_by_row": loss, "brier_by_row": brier,
        "logloss": float(np.sum(loss / len(y))), "brier": float(np.mean(brier)),
        "confusion": {"TN": tn, "FP": fp, "FN": fn, "TP": tp},
        "accuracy": (tn + tp) / len(y), "down_recall": down_recall, "up_recall": up_recall,
        "balanced_accuracy": (down_recall + up_recall) / 2 if down_n and up_n else None,
        "up_predictions": tp + fp, "down_predictions": tn + fn,
        "nullscore_rows": int(np.count_nonzero(z == 0)),
        "reliability": reliability, "ece_fixed10": ece,
        "probability_condition": PROBABILITY_CONDITION,
    }


def direction_rank_diagnostics(labels, scores, *, score_kind):
    """Exact opposite-label rank pairs on raw scores, without fitting.

    Equal scores contribute half a win. Empty/single-class inputs have no
    AUC. Sorting needs O(n log n) time and O(n) memory. Inputs are unchanged.
    """
    _require(type(score_kind) is str
             and score_kind in ("logit_up", "probability_up",
                                "raw_signed_flow_contracts"), "RANK_SCORE_KIND")
    _require(isinstance(scores, np.ndarray) and scores.dtype == np.float64
             and scores.ndim == 1 and scores.flags.c_contiguous,
             "RANK_SCORE_HEADER")
    _require(bool(np.isfinite(scores).all()), "RANK_SCORE_NONFINITE")
    if score_kind == "probability_up":
        _require(bool(((scores >= 0) & (scores <= 1)).all()),
                 "RANK_PROBABILITY_DOMAIN")
    n = len(scores)
    _require(isinstance(labels, np.ndarray) and labels.dtype == np.int8
             and labels.shape == (n,) and labels.flags.c_contiguous,
             "RANK_LABEL_HEADER")
    y = _labels(labels, rows=n) if n else labels
    up = int(np.count_nonzero(y))
    down = n - up
    pairs = up * down
    concordant = tied = distinct = 0
    if n:
        order = np.argsort(scores, kind="mergesort")
        ordered_scores = scores[order]
        starts = np.r_[0, np.flatnonzero(
            ordered_scores[1:] != ordered_scores[:-1]) + 1]
        counts = np.diff(np.r_[starts, n])
        positives = np.add.reduceat(y[order], starts, dtype=np.int64)
        negatives = counts - positives
        lower_negatives = np.cumsum(negatives, dtype=np.int64) - negatives
        concordant = sum(int(a) * int(b)
                         for a, b in zip(positives, lower_negatives))
        tied = sum(int(a) * int(b)
                   for a, b in zip(positives, negatives))
        distinct = len(starts)
    discordant = pairs - concordant - tied
    return {
        "schema_version": "gx1_direction_rank_diagnostics_v1",
        "score_kind": score_kind,
        "rows": n, "up_rows": up, "down_rows": down,
        "distinct_scores": distinct,
        "up_down_pairs": pairs,
        "concordant_pairs": concordant,
        "discordant_pairs": discordant,
        "tied_pairs": tied,
        "untied_pairs": concordant + discordant,
        "auc": (2 * concordant + tied) / (2 * pairs) if pairs else None,
    }


def direction_within_fold_rank_diagnostics(
        labels, scores, fold_ids, *, score_kind):
    """Per-fold rank plus pair-weighted within-fold AUC.

    Pooled cross-fold AUC is mixture diagnostics: changing fold priors can
    rank observations even without discrimination inside any single fold.
    """
    pooled = direction_rank_diagnostics(labels, scores, score_kind=score_kind)
    _require(isinstance(fold_ids, np.ndarray)
             and fold_ids.dtype.kind == "i"
             and fold_ids.shape == (len(scores),)
             and fold_ids.flags.c_contiguous
             and bool((fold_ids >= 0).all()), "RANK_FOLD_HEADER")
    per_fold = []
    for fold in np.unique(fold_ids):
        take = fold_ids == fold
        result = direction_rank_diagnostics(
            labels[take], scores[take], score_kind=score_kind)
        per_fold.append({"fold_id": int(fold), "diagnostics": result})
    totals = {
        key: sum(item["diagnostics"][key] for item in per_fold)
        for key in ("up_down_pairs", "concordant_pairs",
                    "discordant_pairs", "tied_pairs")
    }
    pairs = totals["up_down_pairs"]
    within_auc = (
        (2 * totals["concordant_pairs"] + totals["tied_pairs"]) / (2 * pairs)
        if pairs else None
    )
    return {
        "schema_version": "gx1_direction_within_fold_rank_diagnostics_v1",
        "score_kind": score_kind,
        "primary_scope": "per_fold",
        "per_fold": per_fold,
        "within_fold_pair_counts": totals,
        "pair_weighted_within_fold_auc": within_auc,
        "pooled_crossfold_diagnostic": pooled,
        "pooled_crossfold_is_within_fold_evidence": False,
    }


# A distinct H4 task/state. The historical nonzero-price reference above is unchanged.
H4_LINEAR_SCHEMA = 'gx1_H4_factored_linear_reference_v1'
H4_LINEAR_SCIPY_VERSION = '1.15.3'
H4_LINEAR_DESIGN = {
    'path': '/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/H4_LINEAR_CONTROL_DESIGN_001.json',
    'sha256': '54122e7cc07cc58174a9de8cb9d9675802a3638bad84710258ad12a3c6feb424'}
H4_LINEAR_DESIGN_002 = {
    'path': '/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/H4_LINEAR_CONTROL_DESIGN_002.json',
    'sha256': 'f4c614a33e0ac2bf1272aa1ed6bde241e34d1daf10d4db9f9e6f5fec608b2375'}
_H4_LINEAR_BINDINGS = ('view_contract_sha256', 'normalization_contract_sha256',
    'input_binding_contract_sha256', 'task_contract_sha256', 'fit_prior_contract_sha256')
_H4_LINEAR_ARRAYS = ('coef_f64', 'intercept_f64', 'n_iter_i64')


def _h4_linear_sha(value):
    import hashlib
    import json
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def h4_linear_solver_config(design_ref):
    """One fixed solver budget per exact adopted design; never tune on CONTROL."""
    _require(design_ref in (H4_LINEAR_DESIGN, H4_LINEAR_DESIGN_002), 'H4_LINEAR_SOLVER_DESIGN')
    config = fixed_direction_probability_config()
    if design_ref == H4_LINEAR_DESIGN_002:
        config['max_iter'] = 2000
    return config


def h4_linear_contract(*, feature_width, view_contract_sha256, normalization_contract_sha256,
        input_binding_contract_sha256, task_contract_sha256, fit_prior_contract_sha256, design_ref):
    """Bind a caller-authenticated own input/task identity; no I/O or model work."""
    bindings = dict(zip(_H4_LINEAR_BINDINGS, (view_contract_sha256, normalization_contract_sha256,
        input_binding_contract_sha256, task_contract_sha256, fit_prior_contract_sha256)))
    _require(type(feature_width) is int and feature_width > 0 and design_ref in (H4_LINEAR_DESIGN, H4_LINEAR_DESIGN_002)
        and all(type(v) is str and len(v) == 64 and all(c in '0123456789abcdef' for c in v)
            for v in bindings.values()), 'H4_LINEAR_CONTRACT_BINDINGS')
    value = {'schema_version': H4_LINEAR_SCHEMA + '_contract', 'model_function': 'linear_h4_factored_preference',
        'feature_width': feature_width, **bindings, 'design_ref': dict(design_ref),
        'component_order': ['PREFERENCE_EVENT', 'UP_GIVEN_PREFERENCE_EVENT'],
        'class_order': ['UP', 'DOWN', 'UNRESOLVED'], 'unknown_class': -1,
        'solver_config': h4_linear_solver_config(design_ref), 'sklearn_version': SKLEARN_VERSION,
        'scipy_version': H4_LINEAR_SCIPY_VERSION, 'initial_component_logits_float32': [0.0, 0.0],
        'fit_objective': '[sum_known_BCE_event+sum_directional_BCE_side+(norm2_coef_event+norm2_coef_side)/(2*C)]/n_known',
        'intercept_penalized': False, 'class_weight': None, 'sample_weight': None,
        'primitive_prediction_dtype': 'float32', 'stored_parameter_dtype': 'float64',
        'solver_resume_authority': False, 'Entry_Exit_trade_authority': False}
    return {**value, 'contract_sha256': _h4_linear_sha(value)}


def _require_h4_linear_contract(contract):
    _require(type(contract) is dict and set(_H4_LINEAR_BINDINGS) <= set(contract)
        and {'feature_width', 'design_ref', 'contract_sha256'} <= set(contract), 'H4_LINEAR_CONTRACT_HEADER')
    expected = h4_linear_contract(feature_width=contract['feature_width'], design_ref=contract['design_ref'],
        **{k: contract[k] for k in _H4_LINEAR_BINDINGS})
    _require(contract == expected, 'H4_LINEAR_CONTRACT_IDENTITY')
    return contract


def _h4_linear_support(labels, mask):
    _require(isinstance(labels, np.ndarray) and labels.dtype == np.int64 and labels.ndim == 1
        and len(labels) > 0 and isinstance(mask, np.ndarray) and mask.dtype == np.bool_
        and mask.shape == labels.shape and np.isin(labels[mask], (0, 1, 2)).all()
        and np.all(labels[~mask] == -1), 'H4_LINEAR_TRUE_TARGET_MASKS')
    counts = np.bincount(labels[mask], minlength=3).tolist()
    return {'full_rows': len(labels), 'known_rows': int(mask.sum()), 'unknown_rows': int((~mask).sum()),
        'class_counts': counts, 'event_class_counts': [counts[2], counts[0] + counts[1]],
        'side_class_counts': [counts[1], counts[0]]}


def h4_linear_zero_state(contract):
    """Real fresh LBFGS no-warmstart zero initializer; not native prior bias."""
    spec = _require_h4_linear_contract(contract)
    state = {'schema_version': H4_LINEAR_SCHEMA + '_state', 'contract': dict(spec), 'phase': 'INITIAL',
        'FIT_support': {'full_rows': 0, 'known_rows': 0, 'unknown_rows': 0,
            'class_counts': [0, 0, 0], 'event_class_counts': [0, 0], 'side_class_counts': [0, 0]},
        'coef_f64': np.zeros((2, spec['feature_width']), np.float64),
        'intercept_f64': np.zeros(2, np.float64), 'n_iter_i64': np.zeros(2, np.int64)}
    return require_h4_linear_state(state, contract=spec)


def require_h4_linear_state(state, *, contract):
    """Validate the exact header and three numeric arrays, including disk readback."""
    spec = _require_h4_linear_contract(contract)
    _require(type(state) is dict and set(state) == {'schema_version', 'contract', 'phase', 'FIT_support', *_H4_LINEAR_ARRAYS}
        and state['schema_version'] == H4_LINEAR_SCHEMA + '_state' and state['contract'] == spec
        and state['phase'] in ('INITIAL', 'FIT'), 'H4_LINEAR_STATE_IDENTITY')
    coef, intercept, iterations = (state[k] for k in _H4_LINEAR_ARRAYS)
    _require(isinstance(coef, np.ndarray) and coef.dtype == np.float64
        and coef.shape == (2, spec['feature_width']) and coef.flags.c_contiguous and np.isfinite(coef).all()
        and isinstance(intercept, np.ndarray) and intercept.dtype == np.float64 and intercept.shape == (2,)
        and intercept.flags.c_contiguous and np.isfinite(intercept).all()
        and isinstance(iterations, np.ndarray) and iterations.dtype == np.int64 and iterations.shape == (2,)
        and iterations.flags.c_contiguous and np.all((iterations >= 0) & (iterations <= spec['solver_config']['max_iter'])),
        'H4_LINEAR_NUMERIC_STATE')
    support = state['FIT_support']
    _require(type(support) is dict and set(support) == {'full_rows', 'known_rows', 'unknown_rows',
        'class_counts', 'event_class_counts', 'side_class_counts'}
        and all(type(support[k]) is int and support[k] >= 0 for k in ('full_rows', 'known_rows', 'unknown_rows'))
        and all(type(support[k]) is list and len(support[k]) == n
            and all(type(v) is int and v >= 0 for v in support[k])
            for k, n in (('class_counts', 3), ('event_class_counts', 2), ('side_class_counts', 2))),
        'H4_LINEAR_SUPPORT_HEADER')
    up, down, unresolved = support['class_counts']
    _require(support['full_rows'] == support['known_rows'] + support['unknown_rows']
        and support['known_rows'] == up + down + unresolved
        and support['event_class_counts'] == [unresolved, up + down]
        and support['side_class_counts'] == [down, up], 'H4_LINEAR_SUPPORT_COUNTS')
    if state['phase'] == 'INITIAL':
        _require(support['full_rows'] == 0 and not np.any(coef) and not np.any(intercept) and not np.any(iterations),
            'H4_LINEAR_EXACT_ZERO_INITIAL')
    else:
        _require(all(v > 0 for v in (up, down, unresolved)), 'H4_LINEAR_FIT_BOTH_COMPONENT_CLASSES')
    return state


def _h4_linear_decision(matrix, coef, intercept):
    # Keep sklearn binary decision_function's [n,width]@[width,1]+[1] shape.
    with np.errstate(over='ignore', invalid='ignore'):
        result = (matrix @ coef.reshape(1, -1).T + intercept.reshape(1)).reshape(-1)
    return _logits(result)


def fit_h4_linear_reference(matrix_f64, preference_class_i64, preference_mask_bool, *, contract, split='train'):
    """Two fresh fixed fits on true masks; their sum is the common joint objective."""
    _require(split == 'train', 'H4_LINEAR_TRAIN_ONLY_FIT')
    spec = _require_h4_linear_contract(contract); x = _matrix(matrix_f64, width=spec['feature_width'])
    support = _h4_linear_support(preference_class_i64, preference_mask_bool)
    _require(len(x) == support['full_rows'] and all(v > 0 for v in support['class_counts']),
        'H4_LINEAR_FIT_BOTH_COMPONENT_CLASSES')
    import scipy
    _require(scipy.__version__ == spec['scipy_version'], 'H4_LINEAR_SCIPY_VERSION')
    event_mask = preference_mask_bool
    side_mask = event_mask & (preference_class_i64 < 2)
    coef, intercept, iterations = [], [], []
    for selected, binary in ((event_mask, preference_class_i64[event_mask] < 2),
            (side_mask, preference_class_i64[side_mask] == 0)):
        rows = np.ascontiguousarray(x[selected], dtype=np.float64)
        labels = binary.astype(np.int8, copy=False)
        model = _classifier_type()(**spec['solver_config'])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            model.fit(rows, labels)
        if caught:
            import json
            details = {'component': ('event', 'side')[len(coef)], 'warning_count': len(caught),
                'warnings': [{'category': (w.category.__module__ + '.' + w.category.__qualname__)[:160],
                    'message': str(w.message)[:768], 'message_truncated': len(str(w.message)) > 768}
                    for w in caught[:3]]}
            if len(caught) > 3:
                details['warnings_omitted'] = len(caught) - 3
            actual_iterations = getattr(model, 'n_iter_', None)
            if (isinstance(actual_iterations, np.ndarray) and actual_iterations.shape == (1,)
                    and np.issubdtype(actual_iterations.dtype, np.integer)):
                details['n_iter'] = int(actual_iterations[0])
            _require(False, 'H4_LINEAR_FIT_WARNING:' + json.dumps(details, sort_keys=True, ensure_ascii=False))
        n_iter = _require_classifier(model, width=spec['feature_width'], config=spec['solver_config'])
        own_coef, own_intercept = model.coef_[0].copy(), model.intercept_.copy()
        _require(np.array_equal(_h4_linear_decision(rows, own_coef, own_intercept),
            _logits(model.decision_function(rows))), 'H4_LINEAR_F64_SOLVER_STATE_DECISION_PARITY')
        coef.append(own_coef); intercept.append(float(own_intercept[0])); iterations.append(n_iter)
    state = {'schema_version': H4_LINEAR_SCHEMA + '_state', 'contract': dict(spec), 'phase': 'FIT',
        'FIT_support': support, 'coef_f64': np.ascontiguousarray(coef, dtype=np.float64),
        'intercept_f64': np.asarray(intercept, np.float64), 'n_iter_i64': np.asarray(iterations, np.int64)}
    return require_h4_linear_state(state, contract=spec)


def predict_h4_linear_reference(matrix_f64, state, *, contract):
    """Frozen F64 linear primitives explicitly cast to F32; no refit or solver state."""
    spec = _require_h4_linear_contract(contract); own = require_h4_linear_state(state, contract=spec)
    x = _matrix(matrix_f64, width=spec['feature_width'])
    decisions = np.column_stack([_h4_linear_decision(x, own['coef_f64'][j], own['intercept_f64'][j:j+1]) for j in range(2)])
    with np.errstate(over='ignore', invalid='ignore'):
        logits = decisions.astype(np.float32)
    _require(np.isfinite(logits).all(), 'H4_LINEAR_F32_PRIMITIVE_NONFINITE')
    return {'h4_preference_component_logits': logits,
        'h4_preference_prediction_valid': np.ones((len(x), 1), np.bool_)}


# Frozen H4 attribution is descriptive only; the existing predictor remains canonical.
import math

H4_CONTRIBUTION_QUANTILES = (0.0, 0.5, 0.9, 0.95, 0.99, 1.0)


def _h4_contribution_gamma(operations):
    """IEEE round-to-nearest gamma_k, with no data-dependent tolerance."""
    unit = np.finfo(np.float64).eps / 2
    _require(type(operations) is int and operations >= 0 and operations * unit < 1,
             'H4_CONTRIBUTION_OPERATION_COUNT')
    return float(np.nextafter(operations * unit / (1 - operations * unit), np.inf)) if operations else 0.0


def _h4_contribution_upper(value):
    _require(np.isfinite(value) and value >= 0, 'H4_CONTRIBUTION_FINITE_ERROR_BOUND')
    return float(np.nextafter(value, np.inf))


def _h4_contribution_upper_sum(values):
    return _h4_contribution_upper(math.fsum(values))


def _h4_contribution_moments(values, *, quantiles=False):
    n = len(values)
    _require(values.dtype == np.float64 and values.ndim == 1 and n > 0 and np.isfinite(values).all(),
             'H4_CONTRIBUTION_FINITE_MOMENTS')
    with np.errstate(over='ignore', invalid='ignore'):
        delta = values - values[0]
        centered = delta - np.mean(delta)
        result = {'count': n, 'mean': float(values[0] + np.mean(delta)),
            'population_variance': float(np.mean(centered * centered)),
            'RMS': float(np.sqrt(np.mean(values * values))), 'mean_absolute': float(np.mean(np.abs(values))),
            'min': float(np.min(values)), 'max': float(np.max(values))}
    _require(all(np.isfinite(v) for v in result.values()), 'H4_CONTRIBUTION_MOMENT_OVERFLOW')
    if quantiles:
        q = np.quantile(values, H4_CONTRIBUTION_QUANTILES, method='linear')
        _require(np.isfinite(q).all(), 'H4_CONTRIBUTION_QUANTILE_OVERFLOW')
        result['quantiles'] = {'probabilities': list(H4_CONTRIBUTION_QUANTILES), 'values': q.tolist(), 'method': 'linear'}
    return result


def _h4_contribution_covariance(left, right):
    """Shifted raw moments with an absolute forward bound, including cancellation.

    The circuit has n+n subtractions, n products, 3(n-1) sum additions,
    three divisions, one product and one subtraction: 6n+2 operations. The
    absolute polynomial mass is bounded by two products of the maximum
    shifted magnitudes. The underflow allowance uses IEEE's smallest subnormal.
    """
    n = len(left)
    _require(left.dtype == right.dtype == np.float64 and left.shape == right.shape
        and left.ndim == 1 and np.isfinite(left).all() and np.isfinite(right).all(),
        'H4_CONTRIBUTION_COVARIANCE_INPUTS')
    if not n:
        return {'count': 0, 'defined': False}
    if np.all(left == left[0]) or np.all(right == right[0]):
        return {'count': n, 'defined': True, 'value': 0.0, 'roundoff_bound': 0.0,
                'operations_bound': 0, 'constant_operand_identity': True}
    operations = 6 * n + 2
    with np.errstate(over='ignore', invalid='ignore'):
        a, b = left - left[0], right - right[0]
        value = float(np.sum(a * b) / n - (np.sum(a) / n) * (np.sum(b) / n))
        maximum_a, maximum_b = float(np.max(np.abs(left))), float(np.max(np.abs(right)))
        mass = _h4_contribution_upper(2 * _h4_contribution_upper(
            _h4_contribution_upper(maximum_a + abs(float(left[0])))
            * _h4_contribution_upper(maximum_b + abs(float(right[0])))))
        bound = _h4_contribution_upper_sum([
            _h4_contribution_upper(_h4_contribution_gamma(operations) * mass),
            _h4_contribution_upper(operations * np.finfo(np.float64).smallest_subnormal
                * _h4_contribution_upper_sum([1., maximum_a, maximum_b]))])
    _require(np.isfinite(value) and np.isfinite(bound), 'H4_CONTRIBUTION_COVARIANCE_OVERFLOW')
    return {'count': n, 'defined': True, 'value': value, 'roundoff_bound': bound,
            'operations_bound': operations, 'constant_operand_identity': False}


def _h4_contribution_lineage(lineage, contract, expected_sha):
    _require(type(lineage) is dict and set(lineage) == {'schema_version', 'view_contract_sha256',
        'profile_binding', 'flat_width', 'columns', 'contract_sha256'}
        and type(expected_sha) is str and len(expected_sha) == 64
        and lineage['contract_sha256'] == expected_sha == _h4_linear_sha(
            {k: v for k, v in lineage.items() if k != 'contract_sha256'})
        and lineage['schema_version'] == 'gx1_native_m5_price_path_research_v1_flat_column_lineage'
        and lineage['view_contract_sha256'] == contract['view_contract_sha256']
        and type(lineage['flat_width']) is int and lineage['flat_width'] == contract['feature_width']
        and type(lineage['columns']) is list and len(lineage['columns']) == contract['feature_width'],
        'H4_CONTRIBUTION_LINEAGE_BINDING')
    keys = {'index', 'surface', 'timeframe', 'landmark_position', 'source_row', 'field_name', 'field_index',
            'encoded_name', 'category_value', 'specialist', 'native_xau_d1', 'ctx_cont_alias_index'}
    groups, identities = {}, set()
    for index, column in enumerate(lineage['columns']):
        _require(type(column) is dict and set(column) == keys and type(column['index']) is int
            and column['index'] == index and type(column['specialist']) is str and bool(column['specialist'])
            and type(column['surface']) is str and type(column['field_index']) is int and column['field_index'] >= 0
            and type(column['field_name']) is str and bool(column['field_name'])
            and type(column['encoded_name']) is str and bool(column['encoded_name'])
            and (column['category_value'] is None or type(column['category_value']) is int)
            and type(column['native_xau_d1']) is bool, 'H4_CONTRIBUTION_LINEAGE_COLUMN')
        static = column['surface'] == 'ctx_cat'
        _require((static and column['timeframe'] is column['landmark_position'] is column['source_row'] is None
                  and column['category_value'] is not None)
            or (not static and column['surface'] in ('seq_x', 'seq_m5', 'seq_m15', 'seq_h1', 'seq_h4', 'seq_d1')
                and column['timeframe'] == ('M5' if column['surface'] == 'seq_x' else column['surface'][4:].upper())
                and type(column['landmark_position']) is int and column['landmark_position'] >= 0
                and type(column['source_row']) is int and column['source_row'] >= 0),
            'H4_CONTRIBUTION_LINEAGE_SURFACE')
        identity = (column['surface'], column['landmark_position'], column['field_index'], column['category_value'])
        _require(identity not in identities, 'H4_CONTRIBUTION_LINEAGE_DUPLICATE')
        identities.add(identity)
        key = (column['surface'], column['timeframe'], column['specialist'])
        groups.setdefault(key, []).append(index)
    ordered = sorted(groups, key=lambda k: (k[0], k[1] or '', k[2]))
    return [{'index': i, 'surface': key[0], 'timeframe': key[1], 'specialist': key[2],
             'column_indices': groups[key]} for i, key in enumerate(ordered)]


def _h4_contribution_identity(reference, terms, *, propagation_bound):
    """Bound covariance arithmetic, term summation and logit reconstruction."""
    if not reference['defined']:
        return {'count': 0, 'defined': False}
    values = np.asarray([v['value'] for v in terms], np.float64)
    total = float(np.sum(values))
    residual = float(reference['value'] - total)
    operations = len(terms) + 1  # sum additions and final subtraction, conservatively.
    mass = _h4_contribution_upper_sum([*np.abs(values).tolist(), abs(reference['value'])])
    bound = _h4_contribution_upper_sum([reference['roundoff_bound'],
        *[v['roundoff_bound'] for v in terms], propagation_bound,
        _h4_contribution_upper(_h4_contribution_gamma(operations) * mass),
        operations * np.finfo(np.float64).smallest_subnormal])
    _require(np.isfinite(total) and np.isfinite(residual) and np.isfinite(bound)
        and abs(residual) <= bound, 'H4_CONTRIBUTION_COVARIANCE_IDENTITY')
    return {'count': reference['count'], 'defined': True, 'reference': reference,
            'group_covariance_sum': total, 'residual': residual, 'roundoff_bound': bound,
            'propagation_bound': float(propagation_bound), 'within_bound': True}


def _h4_contribution_cohort(group_values, group_metadata, intercept, logits, labels, known, selected,
                            reconstruction_bound):
    take = np.flatnonzero(selected)
    mask = take[known[take]]
    z, y = logits[mask], labels[mask]
    groups = []
    target_terms, variance_terms = [], []
    for group in group_metadata:
        values = group_values[:, group['index']]
        target = _h4_contribution_covariance(values[mask], y)
        variance = _h4_contribution_covariance(values[mask], z)
        groups.append({'index': group['index'], 'moments': _h4_contribution_moments(values[take], quantiles=True),
                       'target_covariance': target, 'logit_variance_contribution': variance})
        target_terms.append(target); variance_terms.append(variance)
    constant = np.full(len(take), intercept, np.float64)
    intercept_summary = {'value': float(intercept), 'moments': _h4_contribution_moments(constant, quantiles=True),
        'target_covariance': _h4_contribution_covariance(np.full(len(mask), intercept, np.float64), y),
        'logit_variance_contribution': _h4_contribution_covariance(np.full(len(mask), intercept, np.float64), z)}
    target_terms.append(intercept_summary['target_covariance'])
    variance_terms.append(intercept_summary['logit_variance_contribution'])
    bound = float(np.max(reconstruction_bound[mask])) if len(mask) else 0.0
    target_reference, variance_reference = _h4_contribution_covariance(z, y), _h4_contribution_covariance(z, z)
    target_identity = _h4_contribution_identity(target_reference, target_terms,
        propagation_bound=_h4_contribution_upper(bound * _h4_contribution_upper(float(np.ptp(y)))) if len(mask) else 0.0)
    variance_identity = _h4_contribution_identity(variance_reference, variance_terms,
        propagation_bound=_h4_contribution_upper(bound * _h4_contribution_upper(float(np.ptp(z)))) if len(mask) else 0.0)
    return {'rows': len(take), 'known_component_rows': len(mask), 'unknown_component_rows': len(take) - len(mask),
        'groups': groups, 'intercept': intercept_summary,
        'logit_target_covariance_identity': target_identity, 'logit_variance_identity': variance_identity}


def frozen_h4_linear_contribution_report(matrix_f64, state, *, contract, lineage, lineage_contract_sha256,
        preference_class_i64, preference_mask_bool, issue_ns_i64, saved_component_logits_f32):
    """Describe a frozen function on one complete population; never fit or select."""
    spec = _require_h4_linear_contract(contract)
    own = require_h4_linear_state(state, contract=spec)
    _require(own['phase'] == 'FIT', 'H4_CONTRIBUTION_FROZEN_FIT_STATE')
    x = _matrix(matrix_f64, width=spec['feature_width']); n, width = x.shape
    support = _h4_linear_support(preference_class_i64, preference_mask_bool)
    _require(support['full_rows'] == n and isinstance(issue_ns_i64, np.ndarray)
        and issue_ns_i64.dtype == np.int64 and issue_ns_i64.shape == (n,)
        and np.all(issue_ns_i64 > 0) and np.all(np.diff(issue_ns_i64) > 0), 'H4_CONTRIBUTION_POPULATION_AXIS')
    group_metadata = _h4_contribution_lineage(lineage, spec, lineage_contract_sha256)
    saved = saved_component_logits_f32
    _require(isinstance(saved, np.ndarray) and saved.dtype == np.float32 and saved.shape == (n, 2)
        and np.isfinite(saved).all(), 'H4_CONTRIBUTION_SAVED_LOGITS')
    canonical = predict_h4_linear_reference(x, own, contract=spec)['h4_preference_component_logits']
    _require(np.array_equal(canonical.view(np.uint32), np.ascontiguousarray(saved).view(np.uint32)),
             'H4_CONTRIBUTION_SAVED_LOGIT_BITPARITY')
    columns = [{'index': i, 'normalized_input': _h4_contribution_moments(x[:, i]),
                'weighted_components': []} for i in range(width)]
    column_groups = {column: g['index'] for g in group_metadata for column in g['column_indices']}
    months = issue_ns_i64.astype('datetime64[ns]').astype('datetime64[M]')
    month_names = np.unique(months).astype(str).tolist()
    components = []
    for component, name in enumerate(spec['component_order']):
        groups = np.zeros((n, len(group_metadata)), np.float64)
        absolute_mass = np.full(n, abs(own['intercept_f64'][component]), np.float64)
        with np.errstate(over='ignore', invalid='ignore'):
            for column in range(width):
                weighted = x[:, column] * own['coef_f64'][component, column]
                columns[column]['weighted_components'].append(_h4_contribution_moments(weighted))
                groups[:, column_groups[column]] += weighted
                absolute_mass += np.abs(weighted)
            logits = _h4_linear_decision(x, own['coef_f64'][component], own['intercept_f64'][component:component+1])
            rebuilt = np.sum(groups, axis=1) + own['intercept_f64'][component]
            residual = logits - rebuilt
            canonical_operations, grouped_operations = 2 * width + 1, 2 * width + len(group_metadata) + 1
            mass_operations = width + 1
            factor = _h4_contribution_upper_sum([_h4_contribution_gamma(canonical_operations),
                                                 _h4_contribution_gamma(grouped_operations)])
            denominator = np.nextafter(1 - _h4_contribution_gamma(mass_operations), -np.inf)
            bound = np.nextafter(np.nextafter(factor * absolute_mass, np.inf) / denominator, np.inf)
            underflow = (canonical_operations + grouped_operations + mass_operations) * np.finfo(np.float64).smallest_subnormal
            bound = np.nextafter(bound + underflow, np.inf)
        _require(np.isfinite(groups).all() and np.isfinite(residual).all() and np.isfinite(bound).all()
            and np.all(np.abs(residual) <= bound), 'H4_CONTRIBUTION_LOGIT_RECONSTRUCTION')
        known = preference_mask_bool if component == 0 else preference_mask_bool & (preference_class_i64 < 2)
        labels = (preference_class_i64 < 2 if component == 0 else preference_class_i64 == 0).astype(np.float64)
        common = (groups, group_metadata, own['intercept_f64'][component], logits, labels, known)
        largest = int(np.argmax(np.abs(residual)))
        components.append({'name': name, 'canonical_logit_moments': _h4_contribution_moments(logits, quantiles=True),
            'reconstruction': {'maximum_absolute_residual': float(np.abs(residual[largest])),
                'maximum_residual_row_index': largest, 'bound_at_maximum_residual': float(bound[largest]),
                'maximum_roundoff_bound': float(np.max(bound)), 'canonical_operations_bound': canonical_operations,
                'grouped_operations_bound': grouped_operations, 'mass_operations_bound': mass_operations,
                'within_bound': True, 'canonical_logits_replaced': False},
            'pooled': _h4_contribution_cohort(*common, np.ones(n, np.bool_), bound),
            'per_UTC_month': {month: _h4_contribution_cohort(*common, months == np.datetime64(month, 'M'), bound)
                              for month in month_names}})
    return {'schema_version': H4_LINEAR_SCHEMA + '_frozen_contribution_report',
        'linear_contract_sha256': spec['contract_sha256'], 'lineage_contract_sha256': lineage_contract_sha256,
        'view_contract_sha256': spec['view_contract_sha256'], 'rows': n, 'support': support,
        'canonical_saved_F32_logits_bitexact': True, 'primitive_logits_dtype': 'float32',
        'contribution_dtype': 'float64', 'input_columns': columns, 'groups': group_metadata,
        'components': components, 'all_observed_UTC_months': month_names,
        'fit_or_model_selection_performed': False, 'causal_feature_utility_or_economic_edge_proven': False}
