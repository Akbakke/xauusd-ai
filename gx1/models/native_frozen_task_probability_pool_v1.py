"""Fixed two-producer prediction function; no fitting, archive IO or NN calls.

The execution owner authenticates producer/artifact bytes and the common issue
axis. An INITIAL here is a frozen-function baseline, never a new NN factory.
"""
from __future__ import annotations
import copy
import numpy as np
from gx1.models import native_frozen_logit_calibration_v1 as calibration

TIMEFRAMES = calibration.TIMEFRAMES
SCHEMA = 'gx1_native_frozen_task_probability_pool_v1'


def _need(ok, reason):
    if not bool(ok):
        raise ValueError('FROZEN_TASK_PROBABILITY_POOL_' + reason)


def model_contract():
    value = {'schema_version': SCHEMA, 'timeframes': list(TIMEFRAMES),
        'fixed_activity_probability_weight': .5, 'new_fitted_parameters': 0,
        'frozen_calibrator_parameters': 35,
        'frozen_calibrator_contract_sha256': calibration.model_contract()['contract_sha256'],
        'side': 'unchanged frozen calibrator.apply(candidate raw NN logits).side_logits',
        'activity': '0.5*sigmoid(genuine control raw ACT)+0.5*sigmoid(frozen calibrated candidate ACT)',
        'logit_pool': 'logaddexp(logsigmoid(old),logsigmoid(new))-logaddexp(logsigmoid(-old),logsigmoid(-new))',
        'prediction_rule': 'logit>=0; zero ties positive; no fitted threshold',
        'input_dtype': 'two genuine raw NN float32 dictionaries on the same issue and TF axes',
        'output_dtype': 'float64 logits; no clipping or float32 recast',
        'INITIAL_scope': 'fixed frozen prediction-function baseline; no new NN factory claim',
        'runtime_scope': 'two genuine frozen NN backbones; future inference cost unmeasured',
        'source_authentication': 'execution owner authenticates references, embedded model and aligned issue axes',
        'AUC': 'activity ranking can change; retention is not guaranteed',
        'NN_forwards_in_component': 0, 'fit_API': False}
    return {**value, 'contract_sha256': calibration._sha(value)}


def make_model(*, candidate_nn_checkpoint, control_nn_checkpoint,
               frozen_calibrator, frozen_calibrator_ref):
    candidate = calibration._reference(candidate_nn_checkpoint)
    control = calibration._reference(control_nn_checkpoint)
    artifact = calibration._reference(frozen_calibrator_ref)
    calibration._parameters(frozen_calibrator)
    _need(frozen_calibrator['provenance']['frozen_nn_checkpoint'] == candidate,
          'CALIBRATOR_PRODUCER')
    value = {'schema_version': SCHEMA, 'contract_sha256': model_contract()['contract_sha256'],
        'timeframes': list(TIMEFRAMES), 'fixed_activity_probability_weight': .5,
        'provenance': {'candidate_nn_checkpoint': candidate, 'control_nn_checkpoint': control,
                       'frozen_calibrator_ref': artifact},
        'frozen_calibrator': copy.deepcopy(frozen_calibrator)}
    return {**value, 'model_sha256': calibration._sha(value)}


def _require_model(model):
    _need(type(model) is dict and set(model) == {'schema_version', 'contract_sha256',
        'timeframes', 'fixed_activity_probability_weight', 'provenance', 'frozen_calibrator',
        'model_sha256'}, 'MODEL_SCHEMA')
    _need(model['schema_version'] == SCHEMA and model['timeframes'] == list(TIMEFRAMES)
          and model['contract_sha256'] == model_contract()['contract_sha256']
          and type(model['fixed_activity_probability_weight']) is float
          and model['fixed_activity_probability_weight'] == .5, 'FIXED_CONTRACT')
    _need(model['model_sha256'] == calibration._sha({k: v for k, v in model.items()
                                                   if k != 'model_sha256'}), 'MODEL_HASH')
    provenance = model['provenance']
    _need(type(provenance) is dict and set(provenance) == {'candidate_nn_checkpoint',
        'control_nn_checkpoint', 'frozen_calibrator_ref'}, 'PROVENANCE_KEYS')
    for value in provenance.values():
        calibration._reference(value)
    calibration._parameters(model['frozen_calibrator'])
    _need(model['frozen_calibrator']['provenance']['frozen_nn_checkpoint'] ==
          provenance['candidate_nn_checkpoint'], 'CALIBRATOR_PRODUCER')
    return provenance


def _pool_logits(old, new):
    old = old.astype(np.float64, copy=False)
    new = new.astype(np.float64, copy=False)
    positive = np.logaddexp(-np.logaddexp(0., -old), -np.logaddexp(0., -new))
    negative = np.logaddexp(-np.logaddexp(0., old), -np.logaddexp(0., new))
    result = positive - negative
    # Elementwise equality, never a batch-size-dependent whole-array branch.
    return np.where(old == new, old, result)


def apply(model, *, candidate_logits, control_logits, candidate_nn_checkpoint,
          control_nn_checkpoint, frozen_calibrator_ref):
    provenance = _require_model(model)
    provided = {'candidate_nn_checkpoint': calibration._reference(candidate_nn_checkpoint),
        'control_nn_checkpoint': calibration._reference(control_nn_checkpoint),
        'frozen_calibrator_ref': calibration._reference(frozen_calibrator_ref)}
    _need(provided == provenance, 'INPUT_PRODUCERS')
    calibrated = calibration.apply(model['frozen_calibrator'], candidate_logits,
                                   frozen_nn_checkpoint=provenance['candidate_nn_checkpoint'])
    _old_side, old_activity = calibration._logits(control_logits)
    _need(old_activity.shape == calibrated['activity_logits'].shape, 'SAME_ISSUE_SHAPE')
    pooled = _pool_logits(old_activity, calibrated['activity_logits'])
    _need(np.isfinite(pooled).all(), 'POOLED_NONFINITE')
    return {'side_logits': calibrated['side_logits'].copy(), 'activity_logits': pooled}
