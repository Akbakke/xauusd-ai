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
