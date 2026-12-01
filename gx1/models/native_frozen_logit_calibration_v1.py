"""Frozen-NN prediction layer and deterministic TRAIN-only fitting, without IO/NN.

The execution owner authenticates archives/checkpoints and authorizes real fits.
This component never reads provenance files, policy, labels at prediction, or VAL.
"""
from __future__ import annotations
import copy
import hashlib
import json
import re
from pathlib import PurePosixPath
from types import MappingProxyType
import numpy as np

TIMEFRAMES = ('M5', 'M15', 'H1', 'H4', 'D1')
SCHEMA = 'gx1_native_frozen_logit_calibration_v1'
TRAIN_START_NS = 1609459200000000000
TRAIN_END_NS = 1767225600000000000
FIT_CONFIG = MappingProxyType({'activity_ridge': .01, 'max_iterations': 100,
    'activity_gradient_tolerance': 1e-10, 'side_root_tolerance': 1e-12,
    'side_offset_bound': 64., 'armijo_c1': 1e-4, 'backtrack_factor': .5,
    'max_backtracks': 40, 'armijo_roundoff_epsilons': 32})


def _need(ok, reason):
    if not bool(ok):
        raise ValueError('FROZEN_LOGIT_CALIBRATION_' + reason)


def _sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def _array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def _reference(value):
    _need(type(value) is dict and set(value) == {'path', 'sha256'}, 'PROVENANCE_REFERENCE')
    path = value['path']; digest = value['sha256']
    _need(type(path) is str and PurePosixPath(path).is_absolute()
          and '..' not in PurePosixPath(path).parts
          and type(digest) is str and re.fullmatch('[0-9a-f]{64}', digest) is not None,
          'PROVENANCE_REFERENCE')
    return copy.deepcopy(value)


def model_contract():
    value = {'schema_version': SCHEMA, 'timeframes': list(TIMEFRAMES),
        'parameter_count': 35, 'side': 'z_TF + offset_TF',
        'activity': 'bias_TF + sum_k weight_TF,k * same_issue_raw_activity_logit_k',
        'activity_objective': 'own-mask mean BCE + lambda/2 * ||weight_row-e_TF||^2; bias unpenalized',
        'side_objective': 'own-certified-mask mean BCE; offset unpenalized',
        'config': dict(FIT_CONFIG), 'input_dtype': 'float32 raw frozen-NN logits',
        'output_dtype': 'float64 logits; identity copies input values without GEMM',
        'apply_accumulation': 'bias then five separate F64 products/additions in TIMEFRAMES order',
        'prediction_rule': 'logit>=0; zero ties positive; threshold never fitted',
        'fit_scope': 'TRAIN issues [2021-01-01,2026-01-01); each head own known mask',
        'fit_features': 'raw same-issue activity logits only; no labels/masks as features',
        'provenance_authentication': 'execution owner authenticates referenced bytes; pure component does not read files',
        'NN_parameter_updates': 0, 'NN_forwards': 0}
    return {**value, 'contract_sha256': _sha(value)}


def _seal(value):
    return {**value, 'model_sha256': _sha(value)}


def identity_model(*, frozen_nn_checkpoint, train_archive):
    return _seal({'schema_version': SCHEMA,
        'contract_sha256': model_contract()['contract_sha256'], 'timeframes': list(TIMEFRAMES),
        'parameters': {'side_offsets': [0.] * 5, 'activity_weights': np.eye(5).tolist(),
                       'activity_bias': [0.] * 5},
        'provenance': {'frozen_nn_checkpoint': _reference(frozen_nn_checkpoint),
                       'TRAIN_archive': _reference(train_archive)},
        'fit': {'status': 'IDENTITY_UNFITTED'}})


def _parameters(model):
    _need(type(model) is dict and set(model) == {'schema_version', 'contract_sha256',
        'timeframes', 'parameters', 'provenance', 'fit', 'model_sha256'}, 'MODEL_SCHEMA')
    _need(model['schema_version'] == SCHEMA and model['timeframes'] == list(TIMEFRAMES)
          and model['contract_sha256'] == model_contract()['contract_sha256'], 'MODEL_CONTRACT')
    _need(model['model_sha256'] == _sha({k: v for k, v in model.items() if k != 'model_sha256'}),
          'MODEL_HASH')
    provenance = model['provenance']
    _need(type(provenance) is dict and set(provenance) == {'frozen_nn_checkpoint', 'TRAIN_archive'},
          'MODEL_PROVENANCE')
    for value in provenance.values():
        _reference(value)
    p = model['parameters']
    _need(type(p) is dict and set(p) == {'side_offsets', 'activity_weights', 'activity_bias'},
          'PARAMETER_KEYS')
    values = []
    for key, shape in [('side_offsets', (5,)), ('activity_weights', (5, 5)), ('activity_bias', (5,))]:
        raw = np.asarray(p[key])
        _need(raw.shape == shape and raw.dtype.kind in 'fi' and np.isfinite(raw).all(),
              'PARAMETERS_' + key)
        values.append(raw.astype(np.float64, copy=True))
    side, weights, bias = values
    _need(np.all(np.abs(side) <= FIT_CONFIG['side_offset_bound']), 'SIDE_OFFSET_BOUND')
    _need(type(model['fit']) is dict and model['fit'].get('status') in
          ('IDENTITY_UNFITTED', 'CONVERGED_TRAIN_ONLY'), 'FIT_STATUS')
    if model['fit']['status'] == 'IDENTITY_UNFITTED':
        _need(np.array_equal(side, np.zeros(5)) and np.array_equal(weights, np.eye(5))
              and np.array_equal(bias, np.zeros(5)), 'IDENTITY_PARAMETERS')
    else:
        fitted = model['fit']
        _need(fitted.get('config') == dict(FIT_CONFIG) and type(fitted.get('TRAIN_rows')) is int
              and fitted['TRAIN_rows'] > 0, 'FITTED_CONFIG')
        _need(type(fitted.get('first_issue_ns')) is int and type(fitted.get('last_issue_ns')) is int
              and TRAIN_START_NS <= fitted['first_issue_ns'] <= fitted['last_issue_ns'] < TRAIN_END_NS,
              'FITTED_TRAIN_CLOCK')
    return side, weights, bias


def _logits(value):
    _need(type(value) is dict and set(value) == {'side_logits', 'activity_logits'}, 'LOGIT_KEYS')
    arrays = [value[k] for k in ('side_logits', 'activity_logits')]
    _need(all(isinstance(x, np.ndarray) and x.dtype == np.float32 and x.ndim == 2
              and x.shape[1] == 5 and np.isfinite(x).all() for x in arrays)
          and arrays[0].shape == arrays[1].shape and arrays[0].shape[0] > 0, 'LOGIT_ARRAYS')
    return arrays


def _linear(x, weights, bias):
    # Explicit accumulation is identical for full-array and chunked application.
    out = np.full(len(x), bias, dtype=np.float64)
    for k in range(5):
        out += x[:, k] * weights[k]
    return out


def apply(model, logits, *, frozen_nn_checkpoint):
    side, weights, bias = _parameters(model)
    _need(_reference(frozen_nn_checkpoint) == model['provenance']['frozen_nn_checkpoint'],
          'INPUT_CHECKPOINT')
    raw_side, raw_activity = _logits(logits)
    x = raw_activity.astype(np.float64)
    if np.array_equal(side, np.zeros(5)) and np.array_equal(weights, np.eye(5)) \
            and np.array_equal(bias, np.zeros(5)):
        return {'side_logits': raw_side.astype(np.float64, copy=True),
                'activity_logits': x.copy()}
    result_side = raw_side.astype(np.float64) + side
    result_activity = np.column_stack([_linear(x, weights[j], bias[j]) for j in range(5)])
    _need(np.isfinite(result_side).all() and np.isfinite(result_activity).all(), 'APPLY_NONFINITE')
    return {'side_logits': result_side, 'activity_logits': result_activity}


def _sigmoid(z):
    return np.exp(-np.logaddexp(0., -z))


def _nll(z, y):
    return float(np.logaddexp(0., np.where(y, -z, z)).mean())


def _residual(z, y):
    return np.where(y, -_sigmoid(-z), _sigmoid(z))


def _fit_side(z, y):
    bound = FIT_CONFIG['side_offset_bound']; lower, upper = -bound, bound
    gradient = lambda b: float(_residual(z + b, y).mean())
    gl, gu = gradient(lower), gradient(upper)
    _need(gl <= 0 <= gu, 'SIDE_ROOT_NOT_BRACKETED')
    initial = _nll(z, y)
    for iteration in range(1, FIT_CONFIG['max_iterations'] + 1):
        offset = (lower + upper) / 2.; g = gradient(offset)
        if abs(g) <= FIT_CONFIG['side_root_tolerance'] or upper - lower <= FIT_CONFIG['side_root_tolerance']:
            final = _nll(z + offset, y)
            _need(np.isfinite(final) and final <= initial + 32 * np.finfo(float).eps * max(1., abs(initial)),
                  'SIDE_OBJECTIVE')
            return offset, {'iterations': iteration, 'gradient': g,
                'root_tolerance': FIT_CONFIG['side_root_tolerance'], 'offset_bound': bound,
                'NLL_before': initial, 'NLL_after': final, 'converged': True}
        if g < 0: lower = offset
        else: upper = offset
    raise ValueError('FROZEN_LOGIT_CALIBRATION_SIDE_NOT_CONVERGED')


def _activity_eval(theta, x, y, target, derivatives=True):
    z = _linear(x, theta[:5], theta[5])
    _need(np.isfinite(z).all(), 'ACTIVITY_NONFINITE')
    delta = theta[:5] - target; ridge = FIT_CONFIG['activity_ridge']
    value = _nll(z, y) + ridge / 2. * float(delta @ delta)
    if not derivatives: return value
    design = np.column_stack((x, np.ones(len(x))))
    gradient = design.T @ _residual(z, y) / len(y); gradient[:5] += ridge * delta
    curvature = _sigmoid(z) * _sigmoid(-z)
    hessian = design.T @ (curvature[:, None] * design) / len(y)
    hessian[np.arange(5), np.arange(5)] += ridge
    _need(np.isfinite(value) and np.isfinite(gradient).all() and np.isfinite(hessian).all(),
          'ACTIVITY_DERIVATIVES')
    return value, gradient, hessian


def _fit_activity(x, y, index):
    target = np.eye(5)[index]; theta = np.r_[target, 0.]
    initial = _activity_eval(theta, x, y, target, False); history = [initial]
    for iteration in range(FIT_CONFIG['max_iterations'] + 1):
        value, gradient, hessian = _activity_eval(theta, x, y, target)
        norm = float(np.max(np.abs(gradient)))
        if norm <= FIT_CONFIG['activity_gradient_tolerance']:
            _need(value <= initial + 32 * np.finfo(float).eps * max(1., abs(initial)), 'ACTIVITY_OBJECTIVE')
            return theta, {'iterations': iteration, 'gradient_inf_norm': norm,
                'gradient_tolerance': FIT_CONFIG['activity_gradient_tolerance'],
                'ridge_lambda': FIT_CONFIG['activity_ridge'], 'bias_penalized': False,
                'objective_before': initial, 'objective_after': value,
                'NLL_before': _nll(x[:, index], y),
                'NLL_after': _nll(_linear(x, theta[:5], theta[5]), y),
                'objective_history': history, 'converged': True}
        if iteration == FIT_CONFIG['max_iterations']: break
        try: step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError as exc:
            raise ValueError('FROZEN_LOGIT_CALIBRATION_ACTIVITY_SINGULAR') from exc
        descent = float(gradient @ step)
        _need(np.isfinite(step).all() and descent > 0, 'ACTIVITY_DESCENT')
        scale = 1.; accepted = False
        allowance = FIT_CONFIG['armijo_roundoff_epsilons'] * np.finfo(float).eps * max(1., abs(value))
        for _ in range(FIT_CONFIG['max_backtracks']):
            proposed = theta - scale * step
            trial = _activity_eval(proposed, x, y, target, False)
            if trial <= value - FIT_CONFIG['armijo_c1'] * scale * descent + allowance:
                theta = proposed; history.append(trial); accepted = True; break
            scale *= FIT_CONFIG['backtrack_factor']
        _need(accepted, 'ACTIVITY_LINE_SEARCH')
    raise ValueError('FROZEN_LOGIT_CALIBRATION_ACTIVITY_NOT_CONVERGED')


def fit_model(*, logits, truth, masks, issue_ns, frozen_nn_checkpoint, train_archive):
    raw_side, raw_activity = _logits(logits); n = len(raw_side); shape = (n, 5)
    _need(type(truth) is dict and set(truth) == {'side_up', 'activity'}
          and type(masks) is dict and set(masks) == {'side', 'activity'}, 'TRAIN_KEYS')
    _need(all(isinstance(a, np.ndarray) and a.dtype == np.bool_ and a.shape == shape
              for group in (truth, masks) for a in group.values()), 'TRAIN_LABEL_MASK_ARRAYS')
    _need(isinstance(issue_ns, np.ndarray) and issue_ns.dtype == np.int64
          and issue_ns.shape == (n,) and np.all(np.diff(issue_ns) > 0)
          and np.all(issue_ns >= TRAIN_START_NS) and np.all(issue_ns < TRAIN_END_NS), 'TRAIN_ONLY_CLOCK')
    _need(not np.any(masks['side'] & ~(masks['activity'] & truth['activity'])), 'SIDE_REQUIRES_ACTIVE')
    model = identity_model(frozen_nn_checkpoint=frozen_nn_checkpoint, train_archive=train_archive)
    supports = {}; side_info = {}; activity_info = {}; offsets = []; weights = []; biases = []
    x = raw_activity.astype(np.float64)
    for j, tf in enumerate(TIMEFRAMES):
        supports[tf] = {}
        for task, label in [('side', 'side_up'), ('activity', 'activity')]:
            selected = masks[task][:, j]; y = truth[label][selected, j]
            positives = int(y.sum()); negatives = len(y) - positives
            _need(positives > 0 and negatives > 0, 'TRAIN_TWO_CLASSES_' + task + '_' + tf)
            supports[tf][task] = {'known': len(y), 'positive': positives, 'negative': negatives}
        take = masks['side'][:, j]; offset, info = _fit_side(raw_side[take, j].astype(np.float64), truth['side_up'][take, j])
        offsets.append(offset); side_info[tf] = info
        take = masks['activity'][:, j]; theta, info = _fit_activity(x[take], truth['activity'][take, j], j)
        weights.append(theta[:5].tolist()); biases.append(float(theta[5])); activity_info[tf] = info
    model.pop('model_sha256')
    model['parameters'] = {'side_offsets': offsets, 'activity_weights': weights, 'activity_bias': biases}
    model['fit'] = {'status': 'CONVERGED_TRAIN_ONLY', 'config': dict(FIT_CONFIG),
        'TRAIN_rows': n, 'first_issue_ns': int(issue_ns[0]), 'last_issue_ns': int(issue_ns[-1]),
        'issue_ns_sha256': _array_sha(issue_ns), 'logit_sha256': {k: _array_sha(v) for k, v in logits.items()},
        'mask_sha256': {k: _array_sha(v) for k, v in masks.items()},
        'known_label_sha256': {task: [_array_sha(truth[label][masks[task][:, j], j]) for j in range(5)]
                              for task, label in [('side', 'side_up'), ('activity', 'activity')]},
        'support': supports, 'side_diagnostics': side_info, 'activity_diagnostics': activity_info,
        'NN_forwards': 0, 'NN_parameter_updates': 0}
    result = _seal(model); _parameters(result)
    return result
