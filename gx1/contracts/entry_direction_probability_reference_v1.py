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
        canonical = (h4_linear_solver_config(H4_LINEAR_DESIGN), h4_linear_solver_config(H4_LINEAR_DESIGN_002),
            h4_linear_solver_config(H4_HORIZON_REGULARIZATION_DESIGN))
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
    _require(design_ref in (H4_LINEAR_DESIGN, H4_LINEAR_DESIGN_002, H4_HORIZON_REGULARIZATION_DESIGN, H4_FULL_PREFIX_LINEAR_DESIGN), 'H4_LINEAR_SOLVER_DESIGN')
    config = fixed_direction_probability_config()
    if design_ref in (H4_LINEAR_DESIGN_002, H4_HORIZON_REGULARIZATION_DESIGN, H4_FULL_PREFIX_LINEAR_DESIGN):
        config['max_iter'] = 2000
    if design_ref in (H4_HORIZON_REGULARIZATION_DESIGN, H4_FULL_PREFIX_LINEAR_DESIGN):
        config['C'] /= h4_horizon_regularization_ratio()
    return config


def h4_linear_contract(*, feature_width, view_contract_sha256, normalization_contract_sha256,
        input_binding_contract_sha256, task_contract_sha256, fit_prior_contract_sha256, design_ref):
    """Bind a caller-authenticated own input/task identity; no I/O or model work."""
    bindings = dict(zip(_H4_LINEAR_BINDINGS, (view_contract_sha256, normalization_contract_sha256,
        input_binding_contract_sha256, task_contract_sha256, fit_prior_contract_sha256)))
    _require(type(feature_width) is int and feature_width > 0 and design_ref in (H4_LINEAR_DESIGN, H4_LINEAR_DESIGN_002, H4_HORIZON_REGULARIZATION_DESIGN, H4_FULL_PREFIX_LINEAR_DESIGN)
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


# Fixed-group dependency diagnostics; every pre-existing numerical function stays unchanged.
def _h4_dependency_upper(value):
    value = np.asarray(value, np.float64)
    _require(np.isfinite(value).all() and (value >= 0).all(), 'H4_DEPENDENCY_FINITE_BOUND')
    return np.nextafter(value, np.inf)


def _h4_dependency_bound_sum(*terms):
    result = np.zeros_like(np.asarray(terms[0], np.float64))
    for term in terms:
        result = _h4_dependency_upper(result + term)
    return result


def _h4_dependency_bound_reduce(terms):
    result = np.zeros_like(terms[0], dtype=np.float64)
    for term in terms:
        result = _h4_dependency_upper(result + term)
    return result


def _h4_dependency_statistics(values):
    """Vectorized shifted population moments, with the scalar owner's 6n+2 circuit.

    Covariance is E[(x-x0)(y-y0)]-E[x-x0]E[y-y0]. Each pair has
    2n shifts, n products, 3(n-1) sum additions, three divisions, a
    product and a subtraction. Matrix multiplication allocates no n*g*g
    tensor. Bounds describe roundoff, never sampling or causal uncertainty.
    """
    _require(isinstance(values, np.ndarray) and values.dtype == np.float64
        and values.ndim == 2 and values.shape[1] > 0 and np.isfinite(values).all(),
        'H4_DEPENDENCY_STATISTICS_INPUT')
    n, width = values.shape
    if not n:
        return {'count': 0, 'defined': False}
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        shifted = values - values[0]
        shifted_mean = np.sum(shifted, axis=0) / n
        mean = values[0] + shifted_mean
        covariance = (shifted.T @ shifted) / n - np.outer(shifted_mean, shifted_mean)
        maximum = np.max(np.abs(values), axis=0)
        shifted_maximum = _h4_dependency_upper(maximum + np.abs(values[0]))
        mass = _h4_dependency_upper(2 * _h4_dependency_upper(np.outer(shifted_maximum, shifted_maximum)))
        operations = 6 * n + 2
        covariance_bound = _h4_dependency_bound_sum(
            _h4_dependency_upper(_h4_contribution_gamma(operations) * mass),
            _h4_dependency_upper(operations * np.finfo(np.float64).smallest_subnormal
                * _h4_dependency_bound_sum(np.ones((width, width)), maximum[:, None], maximum[None, :])))
        mean_operations = 2 * n + 1  # shifts, sum, division and final origin addition.
        mean_bound = _h4_dependency_bound_sum(
            _h4_dependency_upper(_h4_contribution_gamma(mean_operations)
                * _h4_dependency_upper(maximum + 2 * np.abs(values[0]))),
            _h4_dependency_upper(mean_operations * np.finfo(np.float64).smallest_subnormal
                * _h4_dependency_upper(1 + maximum)))
    _require(np.isfinite(mean).all() and np.isfinite(covariance).all(), 'H4_DEPENDENCY_MOMENT_OVERFLOW')
    constant = np.all(values == values[0], axis=0)
    constant_pairs = constant[:, None] | constant[None, :]
    covariance[constant_pairs] = 0.0
    covariance_bound[constant_pairs] = 0.0
    mean[constant] = values[0, constant]
    mean_bound[constant] = 0.0
    _require(np.all(np.diag(covariance) >= -np.diag(covariance_bound)),
        'H4_DEPENDENCY_NONNEGATIVE_VARIANCE_BOUND')
    symmetry_residual = np.abs(covariance - covariance.T)
    symmetry_bound = _h4_dependency_bound_sum(covariance_bound, covariance_bound.T)
    _require(np.all(symmetry_residual <= symmetry_bound), 'H4_DEPENDENCY_COVARIANCE_SYMMETRY')
    return {'count': n, 'defined': True, 'mean': mean, 'mean_roundoff_bound': mean_bound,
        'mean_operations_bound_per_nonconstant_column': mean_operations,
        'population_covariance': covariance, 'covariance_roundoff_bound': covariance_bound,
        'covariance_operations_bound_per_nonconstant_pair': operations,
        'constant_columns': constant, 'symmetry_maximum_absolute_residual': float(np.max(symmetry_residual)),
        'symmetry_within_roundoff_bound': True}


def _h4_dependency_summary(statistics, *, width):
    """JSON-safe fixed matrices; undefined correlations remain explicit None."""
    if not statistics['defined']:
        return {'count': 0, 'defined': False}
    covariance = statistics['population_covariance'][:width, :width]
    bound = statistics['covariance_roundoff_bound'][:width, :width]
    variance, variance_bound = np.diag(covariance), np.diag(bound)
    constant = statistics['constant_columns'][:width]
    variance_lower = np.nextafter(variance - variance_bound, -np.inf)
    variance_upper = np.nextafter(variance + variance_bound, np.inf)
    resolved = (~constant) & (variance_lower > 0)
    valid = resolved[:, None] & resolved[None, :]
    correlation = np.full((width, width), np.nan, np.float64)
    correlation_bound = np.full_like(correlation, np.nan)
    if np.any(valid):
        row, column = np.nonzero(valid)
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            denominator = np.sqrt(variance[row] * variance[column])
            point = covariance[row, column] / denominator
            lower_product = np.nextafter(variance_lower[row] * variance_lower[column], -np.inf)
            upper_product = np.nextafter(variance_upper[row] * variance_upper[column], np.inf)
            lower_denominator = np.nextafter(np.sqrt(lower_product), -np.inf)
            upper_denominator = np.nextafter(np.sqrt(upper_product), np.inf)
            lower_numerator = np.nextafter(covariance[row, column] - bound[row, column], -np.inf)
            upper_numerator = np.nextafter(covariance[row, column] + bound[row, column], np.inf)
            endpoints = np.stack((lower_numerator / lower_denominator, lower_numerator / upper_denominator,
                                  upper_numerator / lower_denominator, upper_numerator / upper_denominator))
            lower = np.nextafter(np.min(endpoints, axis=0), -np.inf)
            upper = np.nextafter(np.max(endpoints, axis=0), np.inf)
            error = _h4_dependency_upper(np.maximum(np.abs(point - lower), np.abs(upper - point)))
        _require(np.isfinite(point).all() and np.isfinite(error).all()
            and (lower_denominator > 0).all(), 'H4_DEPENDENCY_CORRELATION_OVERFLOW')
        correlation[row, column], correlation_bound[row, column] = point, error
    correlations = [[float(correlation[i, j]) if valid[i, j] else None
                     for j in range(width)] for i in range(width)]
    correlation_bounds = [[float(correlation_bound[i, j]) if valid[i, j] else None
                          for j in range(width)] for i in range(width)]
    _require(np.all(np.abs(correlation[valid] - correlation.T[valid])
                    <= correlation_bound[valid] + correlation_bound.T[valid]),
        'H4_DEPENDENCY_CORRELATION_SYMMETRY')
    return {'count': statistics['count'], 'defined': True,
        'group_mean': statistics['mean'][:width].tolist(),
        'group_mean_roundoff_bound': statistics['mean_roundoff_bound'][:width].tolist(),
        'mean_operations_bound_per_nonconstant_column': statistics['mean_operations_bound_per_nonconstant_column'],
        'population_covariance': covariance.tolist(), 'covariance_roundoff_bound': bound.tolist(),
        'covariance_operations_bound_per_nonconstant_pair': statistics['covariance_operations_bound_per_nonconstant_pair'],
        'population_correlation': correlations, 'correlation_roundoff_bound': correlation_bounds,
        'correlation_point_operations_bound_per_defined_pair': 3,
        'correlation_bound_method': 'outward_covariance_and_positive_variance_intervals',
        'constant_group_indices': np.flatnonzero(constant).tolist(),
        'roundoff_unresolved_variance_group_indices': np.flatnonzero((~constant) & (~resolved)).tolist(),
        'undefined_correlation_pairs': int(np.count_nonzero(~valid)),
        'covariance_symmetry_maximum_absolute_residual': statistics['symmetry_maximum_absolute_residual'],
        'covariance_symmetry_within_roundoff_bound': True, 'correlation_symmetry_within_roundoff_bound': True}


def _h4_dependency_class_mixture(known, conditional, counts, *, width):
    """Binary law of total covariance and Cov(g,Y)=p0*p1*(mu1-mu0)."""
    n = sum(counts)
    result = {'count': n, 'class_counts_binary_0_1': counts,
        'class_conditional': [_h4_dependency_summary(item, width=width) for item in conditional]}
    if not n:
        return {**result, 'defined': False}
    target = known['population_covariance'][:width, width]
    target_bound = known['covariance_roundoff_bound'][:width, width]
    result.update({'known_group_target_covariance': target.tolist(),
        'known_group_target_covariance_roundoff_bound': target_bound.tolist()})
    if not all(counts):
        _require(np.all(target == 0), 'H4_DEPENDENCY_SINGLE_CLASS_TARGET_IDENTITY')
        return {**result, 'defined': True, 'both_classes_observed': False,
            'conditional_mean_difference_defined': False, 'known_target_constant_identity': True}
    p0, p1 = counts[0] / n, counts[1] / n
    first, second = conditional
    delta = second['mean'] - first['mean']
    delta_bound = _h4_dependency_bound_sum(first['mean_roundoff_bound'], second['mean_roundoff_bound'],
        _h4_dependency_upper(_h4_contribution_gamma(1) * (np.abs(first['mean']) + np.abs(second['mean']))),
        np.full(width, np.finfo(np.float64).smallest_subnormal))
    product = p0 * p1
    direct = product * delta
    direct_residual = target - direct
    direct_operations = 6  # two ratios, their product, mean difference, scaling, residual.
    direct_bound = _h4_dependency_bound_sum(target_bound, _h4_dependency_upper(product * delta_bound),
        _h4_dependency_upper(_h4_contribution_gamma(direct_operations) * _h4_dependency_bound_sum(np.abs(target), np.abs(direct))),
        np.full(width, direct_operations * np.finfo(np.float64).smallest_subnormal))
    within = p0 * first['population_covariance'] + p1 * second['population_covariance']
    between = product * np.outer(delta, delta)
    reference = known['population_covariance'][:width, :width]
    residual = reference - (within + between)
    mixture_operations = 12  # ratios/product, two deltas, two between products, within 3, sum, residual.
    delta_propagation = _h4_dependency_bound_sum(
        _h4_dependency_upper(np.outer(np.abs(delta), delta_bound)),
        _h4_dependency_upper(np.outer(delta_bound, np.abs(delta))),
        _h4_dependency_upper(np.outer(delta_bound, delta_bound)))
    mixture_bound = _h4_dependency_bound_sum(known['covariance_roundoff_bound'][:width, :width],
        _h4_dependency_upper(p0 * first['covariance_roundoff_bound']),
        _h4_dependency_upper(p1 * second['covariance_roundoff_bound']),
        _h4_dependency_upper(product * delta_propagation),
        _h4_dependency_upper(_h4_contribution_gamma(mixture_operations)
            * _h4_dependency_bound_sum(np.abs(reference),
                _h4_dependency_upper(p0 * np.abs(first['population_covariance'])),
                _h4_dependency_upper(p1 * np.abs(second['population_covariance'])), np.abs(between))),
        np.full((width, width), mixture_operations * np.finfo(np.float64).smallest_subnormal))
    _require(np.isfinite(direct).all() and np.isfinite(within).all() and np.isfinite(between).all()
        and np.all(np.abs(direct_residual) <= direct_bound)
        and np.all(np.abs(residual) <= mixture_bound), 'H4_DEPENDENCY_CLASS_MIXTURE_IDENTITY')
    return {**result, 'defined': True, 'both_classes_observed': True,
        'class_fractions_binary_0_1': [p0, p1], 'conditional_mean_difference_1_minus_0': delta.tolist(),
        'conditional_mean_difference_roundoff_bound': delta_bound.tolist(),
        'target_covariance_from_class_means': direct.tolist(),
        'target_covariance_identity_residual': direct_residual.tolist(),
        'target_covariance_identity_roundoff_bound': direct_bound.tolist(),
        'target_covariance_identity_operations_bound': direct_operations,
        'weighted_within_class_population_covariance': within.tolist(),
        'between_class_population_covariance': between.tolist(),
        'covariance_identity_residual': residual.tolist(), 'covariance_identity_roundoff_bound': mixture_bound.tolist(),
        'covariance_identity_operations_bound': mixture_operations, 'identities_within_roundoff_bound': True}


def _h4_dependency_cohort(groups, labels, known, selected):
    all_values = groups[selected]
    mask = selected & known
    values, outcomes = groups[mask], labels[mask]
    joined = _h4_dependency_statistics(np.column_stack((values, outcomes)))
    conditional = [_h4_dependency_statistics(values[outcomes == value]) for value in (0, 1)]
    counts = [int(np.count_nonzero(outcomes == value)) for value in (0, 1)]
    width = groups.shape[1]
    return {'rows': len(all_values), 'known_component_rows': len(values),
        'unknown_component_rows': len(all_values) - len(values),
        'all_issues': _h4_dependency_summary(_h4_dependency_statistics(all_values), width=width),
        'component_known_issues': _h4_dependency_summary(joined, width=width),
        'known_class_mixture': _h4_dependency_class_mixture(joined, conditional, counts, width=width)}, joined


def _h4_dependency_month_mixture(pooled, monthly, *, width):
    """Known-mask law of total target covariance over every observed UTC month."""
    n = pooled['count']
    defined = [(name, item) for name, item in monthly.items() if item['count']]
    if not n:
        return {'count': 0, 'defined': False}
    _require(sum(item['count'] for _, item in defined) == n, 'H4_DEPENDENCY_MONTH_PARTITION')
    fractions = np.asarray([item['count'] / n for _, item in defined], np.float64)
    means = np.asarray([item['mean'] for _, item in defined], np.float64)
    errors = np.asarray([item['mean_roundoff_bound'] for _, item in defined], np.float64)
    delta = means - pooled['mean']
    delta_bound = _h4_dependency_bound_sum(errors, pooled['mean_roundoff_bound'][None, :],
        _h4_dependency_upper(_h4_contribution_gamma(1) * (np.abs(means) + np.abs(pooled['mean']))),
        np.full_like(means, np.finfo(np.float64).smallest_subnormal))
    covariances = np.asarray([item['population_covariance'][:width, width] for _, item in defined])
    errors_cov = np.asarray([item['covariance_roundoff_bound'][:width, width] for _, item in defined])
    within_terms = fractions[:, None] * covariances
    between_terms = fractions[:, None] * delta[:, :width] * delta[:, width:]
    within, between = np.sum(within_terms, axis=0), np.sum(between_terms, axis=0)
    reference = pooled['population_covariance'][:width, width]
    residual = reference - (within + between)
    operations = 8 * len(defined)  # ratios, two deltas, within/between products, two sums, join and residual.
    delta_propagation = _h4_dependency_bound_sum(
        _h4_dependency_upper(np.abs(delta[:, :width]) * delta_bound[:, width:]),
        _h4_dependency_upper(delta_bound[:, :width] * np.abs(delta[:, width:])),
        _h4_dependency_upper(delta_bound[:, :width] * delta_bound[:, width:]))
    bound = _h4_dependency_bound_sum(pooled['covariance_roundoff_bound'][:width, width],
        _h4_dependency_bound_reduce(_h4_dependency_upper(fractions[:, None] * errors_cov)),
        _h4_dependency_bound_reduce(_h4_dependency_upper(fractions[:, None] * delta_propagation)),
        _h4_dependency_upper(_h4_contribution_gamma(operations)
            * _h4_dependency_bound_sum(np.abs(reference),
                _h4_dependency_bound_reduce(_h4_dependency_bound_sum(np.abs(within_terms), np.abs(between_terms))))),
        np.full(width, operations * np.finfo(np.float64).smallest_subnormal))
    _require(np.isfinite(within).all() and np.isfinite(between).all()
        and np.all(np.abs(residual) <= bound), 'H4_DEPENDENCY_MONTH_MIXTURE_IDENTITY')
    return {'count': n, 'defined': True, 'known_UTC_months': [name for name, _ in defined],
        'known_rows_by_UTC_month': [item['count'] for _, item in defined], 'known_row_month_fractions': fractions.tolist(),
        'pooled_group_target_covariance': reference.tolist(),
        'weighted_within_month_group_target_covariance': within.tolist(),
        'between_month_group_mean_and_target_prior_covariance': between.tolist(),
        'identity_residual': residual.tolist(), 'identity_roundoff_bound': bound.tolist(),
        'identity_operations_bound_per_group': operations, 'identity_within_roundoff_bound': True}


def frozen_h4_linear_dependency_report(matrix_f64, state, *, contract, lineage, lineage_contract_sha256,
        preference_class_i64, preference_mask_bool, issue_ns_i64, saved_component_logits_f32):
    """One frozen full-matrix/group pass; fixed dependencies, never fit or select.

    Class and month mixtures are descriptive identities on reused development
    issues, not proof of causal feature usefulness, regime change or edge.
    """
    spec = _require_h4_linear_contract(contract)
    own = require_h4_linear_state(state, contract=spec)
    _require(own['phase'] == 'FIT', 'H4_DEPENDENCY_FROZEN_FIT_STATE')
    x = _matrix(matrix_f64, width=spec['feature_width']); n, width = x.shape
    support = _h4_linear_support(preference_class_i64, preference_mask_bool)
    _require(support['full_rows'] == n and isinstance(issue_ns_i64, np.ndarray)
        and issue_ns_i64.dtype == np.int64 and issue_ns_i64.shape == (n,)
        and np.all(issue_ns_i64 > 0) and np.all(np.diff(issue_ns_i64) > 0), 'H4_DEPENDENCY_POPULATION_AXIS')
    metadata = _h4_contribution_lineage(lineage, spec, lineage_contract_sha256)
    saved = saved_component_logits_f32
    _require(isinstance(saved, np.ndarray) and saved.dtype == np.float32 and saved.shape == (n, 2)
        and np.isfinite(saved).all(), 'H4_DEPENDENCY_SAVED_LOGITS')
    canonical = predict_h4_linear_reference(x, own, contract=spec)['h4_preference_component_logits']
    _require(np.array_equal(canonical.view(np.uint32), np.ascontiguousarray(saved).view(np.uint32)),
        'H4_DEPENDENCY_SAVED_LOGIT_BITPARITY')
    columns = {column: group['index'] for group in metadata for column in group['column_indices']}
    months = issue_ns_i64.astype('datetime64[ns]').astype('datetime64[M]')
    month_names = np.unique(months).astype(str).tolist()
    components = []
    for component, name in enumerate(spec['component_order']):
        groups = np.zeros((n, len(metadata)), np.float64)
        mass = np.full(n, abs(own['intercept_f64'][component]), np.float64)
        with np.errstate(over='ignore', invalid='ignore'):
            for column in range(width):
                weighted = x[:, column] * own['coef_f64'][component, column]
                groups[:, columns[column]] += weighted
                mass += np.abs(weighted)
            logits = _h4_linear_decision(x, own['coef_f64'][component], own['intercept_f64'][component:component+1])
            rebuilt = np.sum(groups, axis=1) + own['intercept_f64'][component]
            residual = logits - rebuilt
            canonical_operations, grouped_operations = 2 * width + 1, 2 * width + len(metadata) + 1
            mass_operations = width + 1
            factor = _h4_contribution_upper_sum([_h4_contribution_gamma(canonical_operations),
                                               _h4_contribution_gamma(grouped_operations)])
            denominator = np.nextafter(1 - _h4_contribution_gamma(mass_operations), -np.inf)
            reconstruction_bound = np.nextafter(np.nextafter(factor * mass, np.inf) / denominator, np.inf)
            reconstruction_bound = np.nextafter(reconstruction_bound
                + (canonical_operations + grouped_operations + mass_operations)
                    * np.finfo(np.float64).smallest_subnormal, np.inf)
        _require(np.isfinite(groups).all() and np.isfinite(residual).all()
            and np.isfinite(reconstruction_bound).all() and np.all(np.abs(residual) <= reconstruction_bound),
            'H4_DEPENDENCY_LOGIT_RECONSTRUCTION')
        known = preference_mask_bool if component == 0 else preference_mask_bool & (preference_class_i64 < 2)
        labels = (preference_class_i64 < 2 if component == 0 else preference_class_i64 == 0).astype(np.float64)
        pooled, pooled_statistics = _h4_dependency_cohort(groups, labels, known, np.ones(n, np.bool_))
        monthly, monthly_statistics = {}, {}
        for month in month_names:
            monthly[month], monthly_statistics[month] = _h4_dependency_cohort(
                groups, labels, known, months == np.datetime64(month, 'M'))
        for cohort, selected in [(pooled, np.ones(n, np.bool_)),
                *[(monthly[month], months == np.datetime64(month, 'M')) for month in month_names]]:
            for scope, take in [('all_issues', selected), ('component_known_issues', selected & known)]:
                cohort[scope]['canonical_logit_variance_pair_sum_identity'] = _h4_dependency_pair_sum_identity(
                    cohort[scope], logits[take], reconstruction_bound[take])
        mask = np.flatnonzero(known)
        target_terms = [_h4_contribution_covariance(groups[mask, j], labels[mask]) for j in range(len(metadata))]
        target_reference = _h4_contribution_covariance(logits[mask], labels[mask])
        propagation = (_h4_contribution_upper(float(np.max(reconstruction_bound[mask]))
            * _h4_contribution_upper(float(np.ptp(labels[mask])))) if len(mask) else 0.0)
        target_identity = _h4_contribution_identity(target_reference, target_terms, propagation_bound=propagation)
        largest = int(np.argmax(np.abs(residual)))
        components.append({'name': name,
            'binary_target': 'preference_event' if component == 0 else 'UP_given_preference_event',
            'known_mask': 'original_preference_mask' if component == 0 else 'original_preference_mask_AND_class_UP_or_DOWN',
            'canonical_logit_moments': _h4_contribution_moments(logits, quantiles=True),
            'reconstruction': {'maximum_absolute_residual': float(abs(residual[largest])),
                'maximum_residual_row_index': largest,
                'bound_at_maximum_residual': float(reconstruction_bound[largest]),
                'maximum_roundoff_bound': float(np.max(reconstruction_bound)),
                'canonical_operations_bound': canonical_operations, 'grouped_operations_bound': grouped_operations,
                'mass_operations_bound': mass_operations, 'within_bound': True, 'canonical_logits_replaced': False},
            'pooled': pooled, 'per_UTC_month': monthly,
            'pooled_known_target_month_mixture': _h4_dependency_month_mixture(
                pooled_statistics, monthly_statistics, width=len(metadata)),
            'known_logit_target_covariance_identity': target_identity})
    return {'schema_version': H4_LINEAR_SCHEMA + '_frozen_dependency_report',
        'linear_contract_sha256': spec['contract_sha256'], 'lineage_contract_sha256': lineage_contract_sha256,
        'view_contract_sha256': spec['view_contract_sha256'], 'rows': n, 'support': support,
        'canonical_saved_F32_logits_bitexact': True, 'primitive_logits_dtype': 'float32',
        'contribution_dtype': 'float64', 'groups': metadata, 'group_count': len(metadata),
        'pair_matrix_axes': 'groups_in_unchanged_canonical_index_order',
        'components': components, 'all_observed_UTC_months': month_names,
        'roundoff_bounds_are_sampling_uncertainty': False, 'fit_or_model_selection_performed': False,
        'causal_feature_utility_or_economic_edge_proven': False}


def _h4_dependency_pair_sum_identity(summary, logits, reconstruction_bound):
    """Tie every pair matrix to canonical Var(z), allowing bounded reconstruction.

    If |z-r|<=B for reconstructed r, Popoviciu/Cauchy imply
    |Var(z)-Var(r)| <= B*range(z)+B**2. No independent-row claim follows.
    """
    if not summary['defined']:
        return {'count': 0, 'defined': False}
    covariance = np.asarray(summary['population_covariance'], np.float64)
    covariance_bound = np.asarray(summary['covariance_roundoff_bound'], np.float64)
    reference = _h4_contribution_covariance(logits, logits)
    total = float(np.sum(covariance))
    residual = float(reference['value'] - total)
    maximum = float(np.max(reconstruction_bound))
    propagation = _h4_contribution_upper_sum([
        _h4_contribution_upper(maximum * _h4_contribution_upper(float(np.ptp(logits)))),
        _h4_contribution_upper(maximum * maximum)])
    operations = covariance.size + 1  # matrix sum, final subtraction; conservatively one extra.
    mass = _h4_contribution_upper_sum([*np.abs(covariance).ravel().tolist(), abs(reference['value'])])
    bound = _h4_contribution_upper_sum([reference['roundoff_bound'],
        *covariance_bound.ravel().tolist(), propagation,
        _h4_contribution_upper(_h4_contribution_gamma(operations) * mass),
        operations * np.finfo(np.float64).smallest_subnormal])
    _require(np.isfinite(total) and np.isfinite(residual) and abs(residual) <= bound,
        'H4_DEPENDENCY_PAIR_SUM_VARIANCE_IDENTITY')
    return {'count': len(logits), 'defined': True, 'canonical_logit_variance': reference,
        'sum_group_marginal_variances': float(np.trace(covariance)),
        'twice_sum_upper_cross_group_covariance': float(2 * np.sum(np.triu(covariance, k=1))),
        'full_covariance_matrix_sum': total, 'residual': residual,
        'roundoff_bound': bound, 'reconstruction_propagation_bound': propagation,
        'matrix_sum_operations_bound': operations, 'within_roundoff_bound': True}


# BEGIN GX1 H4 HORIZON REGULARIZATION METADATA 20261205
H4_HORIZON_REGULARIZATION_DESIGN = {
    'path': '/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/H4_LINEAR_HORIZON_REGULARIZATION_DESIGN_20261205_001.json',
    'sha256': 'fb137eb831e08d9967e466549bb3433ca50f19f73e152da6dc797e2c5cba8347'}


def h4_horizon_regularization_ratio():
    """Declared H4/M5 geometric ratio; never an effective-sample-size estimate."""
    from gx1.contracts import market_state_native_m5_targets_v1 as native
    spec = native.contract(); tick_ns = native.TICK_NS
    durations = spec.get('tf_duration_ns')
    _require(type(durations) is dict and type(tick_ns) is int and tick_ns > 0
        and type(durations.get('M5')) is int and durations['M5'] == tick_ns
        and type(durations.get('H4')) is int and durations['H4'] >= tick_ns
        and durations['H4'] % tick_ns == 0, 'H4_HORIZON_CLOCK_CONTRACT')
    return durations['H4'] // tick_ns


_H4_HORIZON_SOURCE_REPLACEMENTS = (('        canonical = (h4_linear_solver_config(H4_LINEAR_DESIGN), h4_linear_solver_config(H4_LINEAR_DESIGN_002))\n', '        canonical = (h4_linear_solver_config(H4_LINEAR_DESIGN), h4_linear_solver_config(H4_LINEAR_DESIGN_002),\n            h4_linear_solver_config(H4_HORIZON_REGULARIZATION_DESIGN))\n'), ("    _require(design_ref in (H4_LINEAR_DESIGN, H4_LINEAR_DESIGN_002), 'H4_LINEAR_SOLVER_DESIGN')\n", "    _require(design_ref in (H4_LINEAR_DESIGN, H4_LINEAR_DESIGN_002, H4_HORIZON_REGULARIZATION_DESIGN), 'H4_LINEAR_SOLVER_DESIGN')\n"), ("    if design_ref == H4_LINEAR_DESIGN_002:\n        config['max_iter'] = 2000\n    return config\n", "    if design_ref in (H4_LINEAR_DESIGN_002, H4_HORIZON_REGULARIZATION_DESIGN):\n        config['max_iter'] = 2000\n    if design_ref == H4_HORIZON_REGULARIZATION_DESIGN:\n        config['C'] /= h4_horizon_regularization_ratio()\n    return config\n"), ('    _require(type(feature_width) is int and feature_width > 0 and design_ref in (H4_LINEAR_DESIGN, H4_LINEAR_DESIGN_002)\n', '    _require(type(feature_width) is int and feature_width > 0 and design_ref in (H4_LINEAR_DESIGN, H4_LINEAR_DESIGN_002, H4_HORIZON_REGULARIZATION_DESIGN)\n'))


def h4_horizon_source_projection(source):
    """Reverse only the exact horizon metadata extension to its retained source."""
    import hashlib
    prior_sha = '0bbe49b87ff8a04e8cc65535ebe598c574ac121c77054aedfd2b806d50f410cd'
    _require(type(source) is str, 'H4_HORIZON_SOURCE_TYPE')
    if hashlib.sha256(source.encode()).hexdigest() == prior_sha:
        return source
    begin = '\n\n# BEGIN GX1 H4 HORIZON REGULARIZATION METADATA 20261205\n'
    end = '# END GX1 H4 HORIZON REGULARIZATION METADATA 20261205\n'
    _require(source.count(begin) == source.count(end) == 1, 'H4_HORIZON_SOURCE_BOUNDARY')
    left = source.index(begin); right = source.index(end, left) + len(end)
    restored = source[:left] + source[right:]
    for old, new in reversed(_H4_HORIZON_SOURCE_REPLACEMENTS):
        _require(restored.count(new) == 1, 'H4_HORIZON_SOURCE_CALLSITE')
        restored = restored.replace(new, old, 1)
    _require(hashlib.sha256(restored.encode()).hexdigest() == prior_sha, 'H4_HORIZON_SOURCE_PRIOR_SHA')
    return restored
# END GX1 H4 HORIZON REGULARIZATION METADATA 20261205


# BEGIN GX1 H4 SUPPORT SIGNAL DIAGNOSTICS 20261205

def h4_support_source_projection(source):
    """Remove only this append-tail; retain the exact qualified horizon source."""
    import hashlib
    prior_sha = '40e4329dd13fdf32e6a9d8e39178314c1d561012ddb14df0994ef6a395a86f87'
    _require(type(source) is str, 'H4_SUPPORT_SOURCE_TYPE')
    if hashlib.sha256(source.encode()).hexdigest() == prior_sha:
        return source
    begin = '\n\n# BEGIN GX1 H4 SUPPORT SIGNAL DIAGNOSTICS 20261205\n'
    end = '# END GX1 H4 SUPPORT SIGNAL DIAGNOSTICS 20261205\n'
    _require(source.count(begin) == source.count(end) == 1 and source.endswith(end),
        'H4_SUPPORT_SOURCE_BOUNDARY')
    restored = source[:source.index(begin)]
    _require(hashlib.sha256(restored.encode()).hexdigest() == prior_sha, 'H4_SUPPORT_SOURCE_PRIOR_SHA')
    return restored


def _h4_support_mean(values):
    """One shifted mean; empty classes remain undefined, with no imputation."""
    n = len(values)
    if not n:
        return None, None
    if np.all(values == values[0]):
        return float(values[0]), 0.0
    maximum = float(np.max(np.abs(values)))
    with np.errstate(over='ignore', invalid='ignore'):
        value = float(values[0] + np.sum(values - values[0]) / n)
        operations = 2 * n + 1
        mass = _h4_contribution_upper_sum([maximum, 2 * abs(float(values[0]))])
        bound = _h4_contribution_upper_sum([
            _h4_contribution_upper(_h4_contribution_gamma(operations) * mass),
            operations * np.finfo(np.float64).smallest_subnormal * _h4_contribution_upper(1 + maximum)])
    _require(np.isfinite(value) and np.isfinite(bound), 'H4_SUPPORT_MEAN_OVERFLOW')
    return value, bound


def _h4_support_weighted(value, error, beta):
    if value is None:
        return None, None
    if beta == 0:
        return 0.0, 0.0
    weighted = float(beta * value)
    bound = _h4_contribution_upper_sum([
        _h4_contribution_upper(abs(float(beta)) * error),
        _h4_contribution_upper(_h4_contribution_gamma(1) * abs(weighted)),
        np.finfo(np.float64).smallest_subnormal])
    _require(np.isfinite(weighted), 'H4_SUPPORT_WEIGHTED_OVERFLOW')
    return weighted, bound


def _h4_support_sum_identity(reference, reference_bound, values, errors, *, propagation_bound):
    """Additive covariance/mean bridges; all tolerances derive from operations."""
    _require(all(v is not None for v in values), 'H4_SUPPORT_IDENTITY_DEFINED_TERMS')
    total = math.fsum(values)
    residual = float(reference - total)
    operations = len(values) + 1
    mass = _h4_contribution_upper_sum([abs(reference), *[abs(v) for v in values]])
    bound = _h4_contribution_upper_sum([reference_bound, *errors, propagation_bound,
        _h4_contribution_upper(_h4_contribution_gamma(operations) * mass),
        operations * np.finfo(np.float64).smallest_subnormal])
    _require(np.isfinite(total) and np.isfinite(residual) and abs(residual) <= bound,
        'H4_SUPPORT_ADDITIVE_IDENTITY')
    return {'defined': True, 'reference': float(reference), 'sum_weighted_column_terms': total,
        'residual': residual, 'roundoff_bound': bound, 'propagation_bound': propagation_bound,
        'sum_operations_bound': operations, 'within_roundoff_bound': True}


def _h4_support_signal_cohort(x, beta, labels, known, selected, group_metadata,
        dependency_cohort, canonical_target_reference, intercept):
    """Column-local temporaries only; no extra population-by-feature matrix."""
    take = np.flatnonzero(selected & known)
    n, width = len(take), x.shape[1]
    y = labels[take]
    counts = [int(np.count_nonzero(y == value)) for value in (0, 1)]
    names = ('mean0', 'mean1', 'mean0_roundoff_bound', 'mean1_roundoff_bound',
        'known_input_population_variance', 'input_variance_roundoff_bound',
        'input_target_covariance', 'input_target_covariance_roundoff_bound',
        'input_target_correlation', 'input_target_correlation_roundoff_bound',
        'class_mean_difference_1_minus_0', 'class_mean_difference_roundoff_bound',
        'covariance_class_mean_identity_residual', 'covariance_class_mean_identity_roundoff_bound',
        'weighted_input_target_covariance', 'weighted_input_target_covariance_roundoff_bound',
        'weighted_class_mean_difference', 'weighted_class_mean_difference_roundoff_bound')
    vectors = {name: [None] * width for name in names}
    maximum = np.zeros(width, np.float64)
    if n:
        product = (counts[0] / n) * (counts[1] / n)
        for column in range(width):
            values = x[take, column]
            maximum[column] = np.max(np.abs(values))
            joined = _h4_dependency_statistics(np.column_stack((values, y)))
            pair = _h4_dependency_summary(joined, width=2)
            covariance = float(joined['population_covariance'][0, 1])
            covariance_bound = float(joined['covariance_roundoff_bound'][0, 1])
            variance = float(joined['population_covariance'][0, 0])
            variance_bound = float(joined['covariance_roundoff_bound'][0, 0])
            mean0, error0 = _h4_support_mean(values[y == 0])
            mean1, error1 = _h4_support_mean(values[y == 1])
            for name, value in [('mean0', mean0), ('mean1', mean1),
                    ('mean0_roundoff_bound', error0), ('mean1_roundoff_bound', error1),
                    ('known_input_population_variance', variance), ('input_variance_roundoff_bound', variance_bound),
                    ('input_target_covariance', covariance), ('input_target_covariance_roundoff_bound', covariance_bound),
                    ('input_target_correlation', pair['population_correlation'][0][1]),
                    ('input_target_correlation_roundoff_bound', pair['correlation_roundoff_bound'][0][1])]:
                vectors[name][column] = value
            weighted, weighted_error = _h4_support_weighted(covariance, covariance_bound, beta[column])
            vectors['weighted_input_target_covariance'][column] = weighted
            vectors['weighted_input_target_covariance_roundoff_bound'][column] = weighted_error
            if all(counts):
                delta = float(mean1 - mean0)
                delta_error = _h4_contribution_upper_sum([error0, error1,
                    _h4_contribution_upper(_h4_contribution_gamma(1) * (abs(mean0) + abs(mean1))),
                    np.finfo(np.float64).smallest_subnormal])
                derived = product * delta
                identity_error = _h4_contribution_upper_sum([covariance_bound,
                    _h4_contribution_upper(product * delta_error),
                    _h4_contribution_upper(_h4_contribution_gamma(6)
                        * _h4_contribution_upper_sum([abs(covariance), abs(derived)])),
                    6 * np.finfo(np.float64).smallest_subnormal])
                residual = float(covariance - derived)
                _require(abs(residual) <= identity_error, 'H4_SUPPORT_COLUMN_CLASS_MEAN_IDENTITY')
                vectors['class_mean_difference_1_minus_0'][column] = delta
                vectors['class_mean_difference_roundoff_bound'][column] = delta_error
                vectors['covariance_class_mean_identity_residual'][column] = residual
                vectors['covariance_class_mean_identity_roundoff_bound'][column] = identity_error
                weighted, weighted_error = _h4_support_weighted(delta, delta_error, beta[column])
                vectors['weighted_class_mean_difference'][column] = weighted
                vectors['weighted_class_mean_difference_roundoff_bound'][column] = weighted_error
    result = {'rows': int(np.count_nonzero(selected)), 'known_component_rows': n,
        'unknown_component_rows': int(np.count_nonzero(selected)) - n,
        'binary_class_counts_0_1': counts, 'column_vectors_in_axis_order': vectors,
        'input_variance_population': 'true_component_known_rows',
        'covariance_operations_bound_per_nonconstant_column': 6 * n + 2 if n else None,
        'class_mean_operations_bound': [2 * count + 1 if count else None for count in counts],
        'covariance_class_mean_identity_operations_bound': 6, 'groups_in_canonical_order': []}
    if not n:
        result['canonical_logit_target_covariance_identity'] = {'defined': False, 'count': 0}
        result['canonical_logit_class_mean_difference_identity'] = {'defined': False, 'count': 0}
        return result
    masses = [_h4_contribution_upper(abs(float(beta[i])) * float(maximum[i])) for i in range(width)]
    target_range = float(np.ptp(y))
    reference = dependency_cohort['known_class_mixture']
    for group in group_metadata:
        indices = group['column_indices']; size = len(indices)
        mass = _h4_contribution_upper_sum(masses[i] for i in indices)
        rounding = _h4_contribution_upper_sum([
            _h4_contribution_upper(_h4_contribution_gamma(2 * size) * mass),
            2 * size * np.finfo(np.float64).smallest_subnormal])
        covariance_identity = _h4_support_sum_identity(reference['known_group_target_covariance'][group['index']],
            reference['known_group_target_covariance_roundoff_bound'][group['index']],
            [vectors['weighted_input_target_covariance'][i] for i in indices],
            [vectors['weighted_input_target_covariance_roundoff_bound'][i] for i in indices],
            propagation_bound=_h4_contribution_upper(rounding * target_range))
        delta_identity = {'defined': False, 'both_classes_observed': False}
        if all(counts):
            delta_identity = _h4_support_sum_identity(reference['conditional_mean_difference_1_minus_0'][group['index']],
                reference['conditional_mean_difference_roundoff_bound'][group['index']],
                [vectors['weighted_class_mean_difference'][i] for i in indices],
                [vectors['weighted_class_mean_difference_roundoff_bound'][i] for i in indices],
                propagation_bound=_h4_contribution_upper(2 * rounding))
        result['groups_in_canonical_order'].append({'index': group['index'],
            'target_covariance_identity': covariance_identity, 'class_mean_difference_identity': delta_identity,
            'weighted_group_row_error_bound': rounding, 'weighted_group_operations_bound': 2 * size})
    operations = 2 * width + 1
    canonical_mass = _h4_contribution_upper_sum([abs(float(intercept)), *masses])
    canonical_rounding = _h4_contribution_upper_sum([
        _h4_contribution_upper(_h4_contribution_gamma(operations) * canonical_mass),
        operations * np.finfo(np.float64).smallest_subnormal])
    result['canonical_logit_target_covariance_identity'] = _h4_support_sum_identity(
        canonical_target_reference['value'], canonical_target_reference['roundoff_bound'],
        vectors['weighted_input_target_covariance'], vectors['weighted_input_target_covariance_roundoff_bound'],
        propagation_bound=_h4_contribution_upper(canonical_rounding * target_range))
    delta_identity = {'defined': False, 'both_classes_observed': False}
    if all(counts):
        # Binary covariance/mean identity derives canonical delta, without another matrix dot.
        delta_reference = canonical_target_reference['value'] / product
        denominator_lower = np.nextafter(product * (1 - _h4_contribution_gamma(3)), -np.inf)
        _require(denominator_lower > 0, 'H4_SUPPORT_CLASS_PRODUCT_POSITIVE')
        delta_reference_bound = _h4_contribution_upper_sum([
            _h4_contribution_upper(canonical_target_reference['roundoff_bound'] / denominator_lower),
            _h4_contribution_upper(_h4_contribution_gamma(4) * abs(delta_reference)),
            4 * np.finfo(np.float64).smallest_subnormal])
        delta_identity = _h4_support_sum_identity(delta_reference, delta_reference_bound,
            vectors['weighted_class_mean_difference'], vectors['weighted_class_mean_difference_roundoff_bound'],
            propagation_bound=_h4_contribution_upper(2 * canonical_rounding))
        delta_identity['canonical_reference_method'] = 'canonical_logit_target_covariance_divided_by_p0_p1'
        delta_identity['reference_class_fraction_and_division_operations_bound'] = 4
    result['canonical_logit_class_mean_difference_identity'] = delta_identity
    return result


def frozen_h4_linear_support_signal_report(matrix_f64, state, *, contract, lineage, lineage_contract_sha256,
        preference_class_i64, preference_mask_bool, issue_ns_i64, saved_component_logits_f32,
        preference_available_ns_i64):
    """All consumed columns, true masks and fixed months; no fitting or selection."""
    support = h4_nominal_support_report(issue_ns_i64=issue_ns_i64,
        preference_class_i64=preference_class_i64, preference_mask_bool=preference_mask_bool,
        preference_available_ns_i64=preference_available_ns_i64)
    dependency = frozen_h4_linear_dependency_report(matrix_f64, state, contract=contract, lineage=lineage,
        lineage_contract_sha256=lineage_contract_sha256, preference_class_i64=preference_class_i64,
        preference_mask_bool=preference_mask_bool, issue_ns_i64=issue_ns_i64,
        saved_component_logits_f32=saved_component_logits_f32)
    metadata = dependency['groups']; n = len(matrix_f64)
    months = issue_ns_i64.astype('datetime64[ns]').astype('datetime64[M]')
    components = []
    for component, reference in enumerate(dependency['components']):
        known = preference_mask_bool if component == 0 else preference_mask_bool & (preference_class_i64 < 2)
        labels = (preference_class_i64 < 2 if component == 0 else preference_class_i64 == 0).astype(np.float64)
        logits = _h4_linear_decision(matrix_f64, state['coef_f64'][component], state['intercept_f64'][component:component+1])
        cohorts = [('pooled', np.ones(n, np.bool_), reference['pooled'])]
        cohorts += [(month, months == np.datetime64(month, 'M'), reference['per_UTC_month'][month])
                    for month in dependency['all_observed_UTC_months']]
        outputs = {}
        for name, selected, group_reference in cohorts:
            mask = selected & known
            target_reference = _h4_contribution_covariance(logits[mask], labels[mask])
            outputs[name] = _h4_support_signal_cohort(matrix_f64, state['coef_f64'][component], labels, known,
                selected, metadata, group_reference, target_reference, state['intercept_f64'][component])
        components.append({'name': reference['name'], 'binary_target': reference['binary_target'],
            'known_mask': reference['known_mask'],
            'exact_zero_weight_column_indices': np.flatnonzero(state['coef_f64'][component] == 0).tolist(),
            'reconstruction': reference['reconstruction'],
            'pooled': outputs.pop('pooled'), 'per_UTC_month': outputs})
    return {'schema_version': H4_LINEAR_SCHEMA + '_frozen_support_signal_report',
        'linear_contract_sha256': dependency['linear_contract_sha256'],
        'lineage_contract_sha256': lineage_contract_sha256, 'view_contract_sha256': dependency['view_contract_sha256'],
        'rows': n, 'target_support': dependency['support'], 'column_axis': lineage['columns'],
        'column_count': matrix_f64.shape[1], 'group_axis': metadata,
        'all_observed_UTC_months': dependency['all_observed_UTC_months'], 'components': components,
        'nominal_support': support, 'canonical_saved_F32_logits_bitexact': True,
        'additional_F64_component_decision_replays_for_column_bridge_per_population': 2,
        'delegated_dependency_additional_F64_component_decision_replays_per_population': 2,
        'canonical_frozen_prediction_calls_per_population': 1,
        'input_units': 'actual_model_consumed_own_FIT_prefix_normalized_columns_and_unchanged_onehot_categories',
        'weighted_units': 'frozen_linear_logit', 'input_columns_are_distinct_indicator_formulas': False,
        'column_statistics_are_learned_weights': False, 'fit_or_model_selection_performed': False,
        'causal_feature_utility_or_economic_edge_proven': False, 'effective_sample_size_estimated': False}


# Scratch append block for the existing pure owner. Requires its np and _require.
# No IO, state construction, fitting, physical-bar inference, or event inference.


def _h4_nominal_interval_geometry(issue, horizon_ns):
    """Exact geometry of equal-width half-open nominal wall-clock intervals."""
    import hashlib
    _require(isinstance(issue, np.ndarray) and issue.dtype == np.int64
        and issue.ndim == 1 and np.all(np.diff(issue) > 0)
        and type(horizon_ns) is int and horizon_ns > 0
        and np.all(issue <= np.iinfo(np.int64).max - horizon_ns),
        'H4_NOMINAL_GEOMETRY_DOMAIN')
    n = len(issue)
    if not n:
        return {'rows': 0, 'defined': False, 'positive_overlap_pairs': 0,
            'endpoint_touch_pairs': 0, 'degree_histogram': {},
            'rows_with_positive_overlap': 0, 'maximum_degree': None,
            'nominal_union_ns': 0, 'nominal_window_exposure_ns': 0,
            'pairwise_nominal_overlap_exposure_ns': 0,
            'covered_clock_concurrency_duration_ns': {},
            'maximum_nominal_concurrency': None,
            'greedy_maximum_nonoverlap_count': 0,
            'greedy_selected_issue_ns_sha256': hashlib.sha256(b'').hexdigest()}
    # All totals use Python integers; summing nanoseconds in int64 can overflow.
    starts = [int(v) for v in issue]
    ends = [v + horizon_ns for v in starts]
    right = np.searchsorted(issue, issue + horizon_ns, side='left')
    # Avoid int64 underflow in the generic helper's left boundary too.
    left = np.asarray([np.searchsorted(issue, v - horizon_ns, side='right')
        for v in starts], np.int64)
    degree = [int(r) - int(l) - 1 for r, l in zip(right, left)]
    pairs = sum(int(r) - i - 1 for i, r in enumerate(right))
    touches = sum(int(np.searchsorted(issue, end, side='right'))
        - int(np.searchsorted(issue, end, side='left')) for end in ends)
    histogram = {}
    for value in degree:
        histogram[str(value)] = histogram.get(str(value), 0) + 1
    _require(sum(degree) == 2 * pairs and min(degree) >= 0,
        'H4_NOMINAL_OVERLAP_DEGREE_IDENTITY')
    events = sorted([(v, 1) for v in starts] + [(v, -1) for v in ends])
    concurrency, previous, maximum, durations = 0, events[0][0], 0, {}
    i = 0
    while i < len(events):
        at = events[i][0]
        if at > previous and concurrency:
            durations[concurrency] = durations.get(concurrency, 0) + at - previous
        delta = 0
        while i < len(events) and events[i][0] == at:
            delta += events[i][1]
            i += 1
        concurrency += delta
        _require(concurrency >= 0, 'H4_NOMINAL_SWEEP_NONNEGATIVE')
        maximum = max(maximum, concurrency)
        previous = at
    _require(concurrency == 0, 'H4_NOMINAL_SWEEP_COMPLETE')
    union = sum(durations.values())
    exposure = sum(k * v for k, v in durations.items())
    pair_exposure = sum((k * (k - 1) // 2) * v for k, v in durations.items())
    _require(exposure == n * horizon_ns, 'H4_NOMINAL_EXPOSURE_IDENTITY')
    chosen, previous_end = [], None
    for i, start in enumerate(starts):
        if previous_end is None or start >= previous_end:
            chosen.append(i)
            previous_end = ends[i]
    chosen_issue = np.ascontiguousarray(issue[np.asarray(chosen, np.int64)])
    return {'rows': n, 'defined': True, 'positive_overlap_pairs': pairs,
        'endpoint_touch_pairs': touches, 'degree_histogram': histogram,
        'rows_with_positive_overlap': sum(v > 0 for v in degree),
        'maximum_degree': max(degree), 'nominal_union_ns': union,
        'nominal_window_exposure_ns': exposure,
        'pairwise_nominal_overlap_exposure_ns': pair_exposure,
        'covered_clock_concurrency_duration_ns': {str(k): v for k, v in sorted(durations.items())},
        'maximum_nominal_concurrency': maximum,
        'greedy_maximum_nonoverlap_count': len(chosen),
        'greedy_selected_issue_ns_sha256': hashlib.sha256(chosen_issue.tobytes()).hexdigest()}


def _h4_nominal_component_runs(issue, labels, original_known, selected, *, component, tick_ns):
    """Binary outcome fragments on the issue clock, not observed price episodes."""
    _require(component in ('event', 'side'), 'H4_NOMINAL_RUN_COMPONENT')
    eligible = original_known if component == 'event' else original_known & (labels < 2)
    outcome = labels < 2 if component == 'event' else labels == 0
    indices = np.flatnonzero(selected & eligible)
    if len(indices):
        split = ((np.diff(indices) != 1) | (np.diff(issue[indices]) != tick_ns)
            | (np.diff(outcome[indices].astype(np.int8)) != 0))
        starts = indices[np.r_[True, split]]
        ends = indices[np.r_[split, True]]
    else:
        starts = ends = np.empty(0, np.int64)
    boundary_names = ('outer_axis_boundary', 'cohort_boundary', 'clock_gap',
        'original_UNKNOWN', 'known_UNRES_excluded_from_side', 'binary_class_change')
    boundaries = {side: {name: 0 for name in boundary_names} for side in ('before', 'after')}
    clipped = {'left_continuation_outside_cohort': 0, 'right_continuation_outside_cohort': 0}
    for side, positions, direction in (('before', starts, -1), ('after', ends, 1)):
        for position in positions:
            adjacent = int(position) + direction
            values = boundaries[side]
            if adjacent < 0 or adjacent >= len(issue):
                values['outer_axis_boundary'] += 1
                continue
            gap = abs(int(issue[int(position)]) - int(issue[adjacent])) != tick_ns
            values['cohort_boundary'] += int(not selected[adjacent])
            values['clock_gap'] += int(gap)
            values['original_UNKNOWN'] += int(not original_known[adjacent])
            values['known_UNRES_excluded_from_side'] += int(
                component == 'side' and original_known[adjacent] and labels[adjacent] == 2)
            values['binary_class_change'] += int(
                eligible[adjacent] and not gap and outcome[adjacent] != outcome[position])
            continues = eligible[adjacent] and not gap and outcome[adjacent] == outcome[position]
            key = 'left_continuation_outside_cohort' if side == 'before' else 'right_continuation_outside_cohort'
            clipped[key] += int(not selected[adjacent] and continues)
    by_class = {}
    for value in (0, 1):
        take = [i for i, start in enumerate(starts) if int(outcome[start]) == value]
        lengths = [int(ends[i] - starts[i] + 1) for i in take]
        spans = [int(issue[ends[i]]) - int(issue[starts[i]]) for i in take]
        lengths_hist, spans_hist = {}, {}
        for length, span in zip(lengths, spans):
            lengths_hist[str(length)] = lengths_hist.get(str(length), 0) + 1
            spans_hist[str(span)] = spans_hist.get(str(span), 0) + 1
        by_class[str(value)] = {'run_fragments': len(take), 'rows': sum(lengths),
            'length_rows_histogram': lengths_hist, 'issue_span_ns_histogram': spans_hist,
            'maximum_length_rows': max(lengths) if lengths else None,
            'maximum_issue_span_ns': max(spans) if spans else None}
    _require(sum(v['rows'] for v in by_class.values()) == len(indices),
        'H4_NOMINAL_RUN_ROW_PARTITION')
    return {'known_component_rows': len(indices), 'run_fragments': len(starts),
        'by_binary_class': by_class, 'adjacent_boundary_flags_nonexclusive': boundaries,
        **clipped, 'scope': 'contiguous known binary labels on issue clock; no market-event or actual-price-path identity'}


def h4_nominal_support_report(*, preference_class_i64, preference_mask_bool, issue_ns_i64,
        preference_available_ns_i64):
    """Nominal H4 overlap and binary-label support, using no additional payload."""
    from gx1.contracts import market_state_native_m5_targets_v1 as target_owner
    specification = target_owner.issue_path_contract()
    horizon = int(specification['horizon_minutes'][specification['timeframes'].index('H4')]) * 60_000_000_000
    tick = int(target_owner.TICK_NS)
    labels, known, issue = preference_class_i64, preference_mask_bool, issue_ns_i64
    available = preference_available_ns_i64
    support = _h4_linear_support(labels, known)
    _require(isinstance(issue, np.ndarray) and issue.dtype == np.int64 and issue.ndim == 1
        and len(issue) == support['full_rows'] and len(issue) > 0 and np.all(np.diff(issue) > 0)
        and np.all(issue > 0) and np.all(issue % tick == 0)
        and np.all(issue <= np.iinfo(np.int64).max - horizon) and horizon > 0
        and tick > 0 and horizon % tick == 0, 'H4_NOMINAL_SUPPORT_AXIS')
    _require(isinstance(available, np.ndarray) and available.dtype == np.int64
        and available.shape == issue.shape
        and np.array_equal(available, np.where(known, issue + horizon, -1)),
        'H4_NOMINAL_EXACT_KNOWN_AVAILABILITY_UNKNOWN_MINUS1')
    month = issue.astype('datetime64[ns]').astype('datetime64[M]')
    calendar = np.arange(month[0], month[-1] + np.timedelta64(1, 'M'), dtype='datetime64[M]')
    def cohort(selected):
        masks = {'all_issues': selected, 'event_known': selected & known,
            'side_known': selected & known & (labels < 2)}
        geometry = {name: _h4_nominal_interval_geometry(issue[mask], horizon)
            for name, mask in masks.items()}
        for value in geometry.values():
            _require(value['maximum_nominal_concurrency'] is None
                or value['maximum_nominal_concurrency'] <= horizon // tick,
                'H4_NOMINAL_GRID_CONCURRENCY_BOUND')
        return {'rows': int(selected.sum()), 'original_known_rows': int((selected & known).sum()),
            'original_UNKNOWN_rows': int((selected & ~known).sum()),
            'class_counts_UP_DOWN_UNRES': np.bincount(labels[selected & known], minlength=3).tolist(),
            'issue_clock_gap_count': int((np.diff(issue[selected]) != tick).sum()),
            'geometry': geometry,
            'binary_outcome_runs': {component: _h4_nominal_component_runs(
                issue, labels, known, selected, component=component, tick_ns=tick)
                for component in ('event', 'side')}}
    pooled = cohort(np.ones(len(issue), np.bool_))
    monthly = {str(value): cohort(month == value) for value in calendar}
    cross_month = {}
    for name in pooled['geometry']:
        count = pooled['geometry'][name]['positive_overlap_pairs'] - sum(
            value['geometry'][name]['positive_overlap_pairs'] for value in monthly.values())
        touches = pooled['geometry'][name]['endpoint_touch_pairs'] - sum(
            value['geometry'][name]['endpoint_touch_pairs'] for value in monthly.values())
        _require(count >= 0 and touches >= 0, 'H4_NOMINAL_MONTH_PAIR_PARTITION')
        cross_month[name] = {'positive_overlap_pairs': count, 'endpoint_touch_pairs': touches}
    _require(sum(value['rows'] for value in monthly.values()) == len(issue),
        'H4_NOMINAL_MONTH_ROW_PARTITION')
    return {'schema_version': 'gx1_H4_nominal_issue_support_v1',
        'target_contract_sha256': specification['contract_sha256'],
        'horizon_ns': horizon, 'tick_ns': tick, 'geometric_overlap_factor': horizon // tick,
        'interval_semantics': 'nominal half-open wall-clock [issue,issue+canonical_H4_horizon); positive-duration overlap; endpoint touches separate',
        'availability_semantics': 'known availability=issue+horizon, UNKNOWN=-1; full-window maturity, not last observed source bar or peak',
        'known_availability_lag_ns_histogram': {str(horizon): int(known.sum())} if known.any() else {},
        'UNKNOWN_availability_minus1_rows': int((~known).sum()),
        'month_semantics': 'assigned by issue month; outcome windows remain unclipped; month packing and union are local and not additive',
        'packing_proof': 'equal positive widths imply start order=end order; earliest-finish greedy is maximum-cardinality by exchange; disjoint intervals can remain statistically dependent',
        'pooled': pooled, 'per_UTC_month': monthly, 'cross_month_pairs': cross_month,
        'existing_phase_and_leave_week_scores_recomputed': False,
        'physical_source_bar_overlap_measured': False, 'actual_price_path_sharing_measured': False,
        'effective_sample_size_estimated': False, 'statistical_independence_claimed': False,
        'market_event_identity_measured': False}

# END GX1 H4 SUPPORT SIGNAL DIAGNOSTICS 20261205


# BEGIN GX1 H4 FULL PREFIX METADATA 20261205
H4_FULL_PREFIX_LINEAR_DESIGN = {
    'path': '/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001/H4_FULL_PREFIX_LINEAR_DESIGN_20261205_001.json',
    'sha256': '786b8a4b0ab1e8474531403f9e75a63101e24bdc958a720c8c51e02d7fad3fef'}


_H4_FULL_PREFIX_SOURCE_REPLACEMENTS = (("    _require(design_ref in (H4_LINEAR_DESIGN, H4_LINEAR_DESIGN_002, H4_HORIZON_REGULARIZATION_DESIGN), 'H4_LINEAR_SOLVER_DESIGN')\n", "    _require(design_ref in (H4_LINEAR_DESIGN, H4_LINEAR_DESIGN_002, H4_HORIZON_REGULARIZATION_DESIGN, H4_FULL_PREFIX_LINEAR_DESIGN), 'H4_LINEAR_SOLVER_DESIGN')\n"), ('    if design_ref in (H4_LINEAR_DESIGN_002, H4_HORIZON_REGULARIZATION_DESIGN):\n', '    if design_ref in (H4_LINEAR_DESIGN_002, H4_HORIZON_REGULARIZATION_DESIGN, H4_FULL_PREFIX_LINEAR_DESIGN):\n'), ('    if design_ref == H4_HORIZON_REGULARIZATION_DESIGN:\n', '    if design_ref in (H4_HORIZON_REGULARIZATION_DESIGN, H4_FULL_PREFIX_LINEAR_DESIGN):\n'), ('    _require(type(feature_width) is int and feature_width > 0 and design_ref in (H4_LINEAR_DESIGN, H4_LINEAR_DESIGN_002, H4_HORIZON_REGULARIZATION_DESIGN)\n', '    _require(type(feature_width) is int and feature_width > 0 and design_ref in (H4_LINEAR_DESIGN, H4_LINEAR_DESIGN_002, H4_HORIZON_REGULARIZATION_DESIGN, H4_FULL_PREFIX_LINEAR_DESIGN)\n'))


def h4_full_prefix_source_projection(source):
    """Reverse only four metadata sites and this tail to the retained pure source."""
    import hashlib
    prior_sha = 'd0aa198a4569921cde35fde308f125e975cf6fba9eaa486cbb990a40551842e7'
    _require(type(source) is str, 'H4_FULL_PREFIX_SOURCE_TYPE')
    if hashlib.sha256(source.encode()).hexdigest() == prior_sha:
        return source
    begin = '\n\n# BEGIN GX1 H4 FULL PREFIX METADATA 20261205\n'
    end = '# END GX1 H4 FULL PREFIX METADATA 20261205\n'
    _require(source.count(begin) == source.count(end) == 1 and source.endswith(end),
        'H4_FULL_PREFIX_SOURCE_BOUNDARY')
    restored = source[:source.index(begin)]
    for old, new in reversed(_H4_FULL_PREFIX_SOURCE_REPLACEMENTS):
        _require(restored.count(new) == 1, 'H4_FULL_PREFIX_SOURCE_CALLSITE')
        restored = restored.replace(new, old, 1)
    _require(hashlib.sha256(restored.encode()).hexdigest() == prior_sha, 'H4_FULL_PREFIX_SOURCE_PRIOR_SHA')
    return restored
# END GX1 H4 FULL PREFIX METADATA 20261205
