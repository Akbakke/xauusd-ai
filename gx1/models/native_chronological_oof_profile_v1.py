"""Pure chronological OOF provenance and the unchanged 35-parameter procedure.

The execution owner authenticates referenced bytes, producer plans/full10/FINAL,
actual prefix statistics, target certificates and meta-seal dependencies. This
module has no IO, CLI, NN, admission or serving authority. Its apply API consumes
one whole authenticated F3/F4 paired archive, never an anonymous checkpoint.
"""
from __future__ import annotations
import copy
import re
import numpy as np
from gx1.models import native_frozen_logit_calibration_v1 as calibration
from gx1.models import native_frozen_task_probability_pool_v1 as pool

TIMEFRAMES = calibration.TIMEFRAMES
SCHEMA = 'gx1_native_chronological_oof_profile_v1'
TICK_NS = 300_000_000_000
FIT_LOWER_NS = 1609459200000000000
# Exact populations measured in the qualified OOF plan, not guessed calendars.
_FOLDS = {
    'F1': (1640995200000000000, 1672531200000000000, 70579, 70881),
    'F2': (1672531200000000000, 1704067200000000000, 141460, 70684),
    'F3': (1704067200000000000, 1735689600000000000, 212144, 71208),
    'F4': (1735689600000000000, 1767225600000000000, 283352, 70922),
}
_REFS = ('normalization', 'prior', 'input_binding', 'factory_INITIAL', 'checkpoint',
         'producer_plan', 'result', 'terminal', 'acceptance', 'physical_FINAL',
         'source_qualification', 'raw_archive')
_FIT_HASHES = ('issue_ns_sha256', 'source_rows_sha256', 'all_TF_maturity_sha256')
_SCORE_HASHES = ('issue_ns_sha256', 'source_rows_sha256', 'target_start_ns_sha256',
                 'side_mask_sha256', 'activity_mask_sha256', 'side_up_sha256', 'activity_sha256')
_KEYS = ('side_logits', 'activity_logits')


def _need(ok, reason):
    if not bool(ok):
        raise ValueError('CHRONOLOGICAL_OOF_' + reason)


def _hash(value):
    _need(type(value) is str and re.fullmatch('[0-9a-f]{64}', value) is not None, 'SHA256')
    return value


def _ref(value):
    return calibration._reference(value)


def _sha(value):
    return calibration._sha(value)


def _array_sha(value):
    return calibration._array_sha(value)


def fold_spec(fold_id):
    _need(type(fold_id) is str and fold_id in _FOLDS, 'FOLD_ID')
    start, end, fit_rows, score_rows = _FOLDS[fold_id]
    return {'fold_id': fold_id, 'fit_lower_ns': FIT_LOWER_NS, 'fit_upper_ns': start,
            'fit_rows': fit_rows, 'score_lower_ns': start, 'score_upper_ns': end, 'score_rows': score_rows}


def model_contract():
    value = {'schema_version': SCHEMA, 'timeframes': list(TIMEFRAMES), 'parameter_count': 35,
        'numerical_procedure': calibration.model_contract(), 'fixed_activity_probability_weight': .5,
        'fit_fold_ids': ['F1', 'F2'], 'prediction_fold_ids': ['F3', 'F4'],
        'folds': [fold_spec(k) for k in _FOLDS], 'new_thresholds_or_class_quotas': False,
        'legacy_artifacts_accepted': False, 'input_dtype': 'paired genuine F32 raw NN logits',
        'output_dtype': 'F64, no clipping or recast',
        'meta_order': 'F1/F2 raw OOF sealed, fit once, meta seal bound by F3/F4 producer plans before execution',
        'reference_scores': 'each fold own earlier prior/cutoff; no pooled changing-prior AUC',
        'scope': 'whole-fold offline OOF arrays; caller authenticates actual producer/target/statistics/seal bytes'}
    return {**value, 'contract_sha256': _sha(value)}


def _producer(value):
    fields = {'fold_id', 'branch', 'procedure', 'fit', 'score', 'logit_sha256', 'meta_seal'} | set(_REFS)
    _need(type(value) is dict and set(value) == fields, 'PRODUCER_FIELDS')
    spec = fold_spec(value['fold_id'])
    _need(value['branch'] in ('C', 'O') and type(value['branch']) is str, 'BRANCH')
    _ref(value['procedure'])
    for key in _REFS:
        _ref(value[key])
    fit, score = value['fit'], value['score']
    _need(type(fit) is dict and set(fit) == set(_FIT_HASHES) | {'lower_ns', 'upper_ns', 'rows', 'max_issue_ns', 'max_validity_ns'}, 'FIT_FIELDS')
    _need(type(score) is dict and set(score) == set(_SCORE_HASHES) | {'lower_ns', 'upper_ns', 'rows'}, 'SCORE_FIELDS')
    for key in ('lower_ns', 'upper_ns', 'rows', 'max_issue_ns', 'max_validity_ns'):
        _need(type(fit[key]) is int, 'FIT_INTEGER')
    for key in ('lower_ns', 'upper_ns', 'rows'):
        _need(type(score[key]) is int, 'SCORE_INTEGER')
    _need((fit['lower_ns'], fit['upper_ns'], fit['rows']) ==
          (spec['fit_lower_ns'], spec['fit_upper_ns'], spec['fit_rows']), 'EXACT_EARLIER_FIT')
    _need((score['lower_ns'], score['upper_ns'], score['rows']) ==
          (spec['score_lower_ns'], spec['score_upper_ns'], spec['score_rows']), 'EXACT_SCORE_YEAR')
    _need(fit['lower_ns'] <= fit['max_issue_ns'] < fit['max_validity_ns'] < fit['upper_ns']
          and fit['max_issue_ns'] % TICK_NS == fit['max_validity_ns'] % TICK_NS == 0,
          'STRICT_ALL_TF_MATURITY')
    for key in _FIT_HASHES:
        _hash(fit[key])
    for key in _SCORE_HASHES:
        _hash(score[key])
    _need(type(value['logit_sha256']) is dict and set(value['logit_sha256']) == set(_KEYS), 'LOGIT_HASH_FIELDS')
    for digest in value['logit_sha256'].values():
        _hash(digest)
    if value['fold_id'] in ('F1', 'F2'):
        _need(value['meta_seal'] is None, 'NO_META_SEAL_BEFORE_META_FIT')
    else:
        _ref(value['meta_seal'])
    return copy.deepcopy(value)


def make_pair(*, control, candidate):
    c, o = _producer(control), _producer(candidate)
    _need(c['branch'] == 'C' and o['branch'] == 'O' and c['fold_id'] == o['fold_id'], 'PAIRED_ROLES')
    common = ('procedure', 'fit', 'score', 'normalization', 'prior', 'input_binding', 'meta_seal')
    _need(all(c[k] == o[k] for k in common), 'SAME_FOLD_POPULATION_AND_STATISTICS')
    _need(c['checkpoint'] != o['checkpoint'] and c['raw_archive'] != o['raw_archive'], 'TWO_AUTHENTIC_BRANCH_PRODUCERS')
    value = {'schema_version': SCHEMA + '_pair', 'fold_id': c['fold_id'],
             'procedure': c['procedure'], 'control': c, 'candidate': o}
    return {**value, 'pair_sha256': _sha(value)}


def _pair(value):
    _need(type(value) is dict and set(value) == {'schema_version', 'fold_id', 'procedure', 'control', 'candidate', 'pair_sha256'}, 'PAIR_FIELDS')
    canonical = make_pair(control=value['control'], candidate=value['candidate'])
    _need(value == canonical, 'PAIR_HASH_OR_IDENTITY')
    return canonical


def _distinct_fold_artifacts(pairs):
    seen = {key: set() for key in ('normalization', 'prior', 'input_binding', 'factory_INITIAL', 'checkpoint', 'raw_archive')}
    for pair in pairs:
        for key in seen:
            values = {(d[key]['path'], d[key]['sha256']) for d in (pair['control'], pair['candidate'])}
            _need(not (seen[key] & values), 'NO_CROSS_FOLD_REUSE_' + key)
            seen[key].update(values)


def make_training_manifest(*, procedure_ref, pairs):
    procedure = _ref(procedure_ref)
    _need(type(pairs) is list and len(pairs) == 2, 'EXACT_META_FIT_FOLDS')
    checked = [_pair(p) for p in pairs]
    _need([p['fold_id'] for p in checked] == ['F1', 'F2']
          and all(p['procedure'] == procedure for p in checked), 'ORDERED_F1_F2_SAME_PROCEDURE')
    _distinct_fold_artifacts(checked)
    value = {'schema_version': SCHEMA + '_training_manifest', 'procedure': procedure, 'pairs': checked,
             'fit_fold_ids': ['F1', 'F2'], 'fit_rows': sum(p['candidate']['score']['rows'] for p in checked)}
    return {**value, 'manifest_sha256': _sha(value)}


def _manifest(value):
    _need(type(value) is dict and set(value) == {'schema_version', 'procedure', 'pairs', 'fit_fold_ids', 'fit_rows', 'manifest_sha256'}, 'MANIFEST_FIELDS')
    canonical = make_training_manifest(procedure_ref=value['procedure'], pairs=value['pairs'])
    _need(value == canonical, 'MANIFEST_HASH_OR_IDENTITY')
    return canonical


def make_prediction_context(*, training_manifest_ref, meta_seal_ref, calibration_model_sha256, pair):
    checked = _pair(pair); seal = _ref(meta_seal_ref)
    _need(checked['fold_id'] in ('F3', 'F4'), 'EXACT_LATER_PREDICTION_FOLD')
    _need(checked['control']['meta_seal'] == checked['candidate']['meta_seal'] == seal, 'PRODUCERS_BOUND_META_SEAL')
    value = {'schema_version': SCHEMA + '_prediction_context', 'training_manifest_ref': _ref(training_manifest_ref),
             'meta_seal': seal, 'calibration_model_sha256': _hash(calibration_model_sha256), 'pair': checked}
    return {**value, 'context_sha256': _sha(value)}


def _context(value, model):
    _need(type(value) is dict and set(value) == {'schema_version', 'training_manifest_ref', 'meta_seal', 'calibration_model_sha256', 'pair', 'context_sha256'}, 'PREDICTION_CONTEXT_FIELDS')
    canonical = make_prediction_context(training_manifest_ref=value['training_manifest_ref'], meta_seal_ref=value['meta_seal'],
        calibration_model_sha256=value['calibration_model_sha256'], pair=value['pair'])
    _need(value == canonical, 'CONTEXT_HASH_OR_IDENTITY')
    manifest = model['provenance']['training_manifest']
    _need(value['training_manifest_ref'] == model['provenance']['training_manifest_ref']
          and value['calibration_model_sha256'] == model['model_sha256']
          and value['pair']['procedure'] == manifest['procedure'], 'SAME_SEALED_META_PROCEDURE')
    _distinct_fold_artifacts(manifest['pairs'] + [value['pair']])
    return canonical


def identity_model(*, training_manifest, training_manifest_ref):
    manifest = _manifest(training_manifest)
    value = {'schema_version': SCHEMA, 'contract_sha256': model_contract()['contract_sha256'],
        'timeframes': list(TIMEFRAMES),
        'parameters': {'side_offsets': [0.] * 5, 'activity_weights': np.eye(5).tolist(), 'activity_bias': [0.] * 5},
        'provenance': {'training_manifest': manifest, 'training_manifest_ref': _ref(training_manifest_ref)},
        'fit': {'status': 'IDENTITY_OOF_UNFITTED'}}
    return {**value, 'model_sha256': _sha(value)}


def _parameters(model):
    _need(type(model) is dict and set(model) == {'schema_version', 'contract_sha256', 'timeframes', 'parameters', 'provenance', 'fit', 'model_sha256'}, 'MODEL_FIELDS')
    _need(model['schema_version'] == SCHEMA and model['contract_sha256'] == model_contract()['contract_sha256']
          and model['timeframes'] == list(TIMEFRAMES) and model['model_sha256'] == _sha({k: v for k, v in model.items() if k != 'model_sha256'}), 'MODEL_HASH_OR_CONTRACT')
    provenance = model['provenance']
    _need(type(provenance) is dict and set(provenance) == {'training_manifest', 'training_manifest_ref'}, 'MODEL_TYPED_OOF_PROVENANCE')
    manifest = _manifest(provenance['training_manifest']); _ref(provenance['training_manifest_ref'])
    p = model['parameters']; _need(type(p) is dict and set(p) == {'side_offsets', 'activity_weights', 'activity_bias'}, 'PARAMETER_FIELDS')
    arrays = []
    for key, shape in (('side_offsets', (5,)), ('activity_weights', (5, 5)), ('activity_bias', (5,))):
        raw = np.asarray(p[key])
        _need(raw.shape == shape and raw.dtype.kind in 'fi' and np.isfinite(raw).all(), 'FINITE_PARAMETER_SHAPE')
        arrays.append(raw.astype(np.float64, copy=True))
    side, weights, bias = arrays
    _need(np.all(np.abs(side) <= calibration.FIT_CONFIG['side_offset_bound']), 'SIDE_BOUND')
    fit = model['fit']; _need(type(fit) is dict, 'FIT_FIELDS')
    if fit.get('status') == 'IDENTITY_OOF_UNFITTED':
        _need(set(fit) == {'status'} and np.array_equal(side, np.zeros(5))
              and np.array_equal(weights, np.eye(5)) and np.array_equal(bias, np.zeros(5)), 'IDENTITY_PARAMETERS')
    else:
        _need(fit.get('status') == 'CONVERGED_OOF_META_TRAIN_ONLY' and fit.get('config') == dict(calibration.FIT_CONFIG)
              and type(fit.get('OOF_rows')) is int and fit['OOF_rows'] == manifest['fit_rows']
              and fit.get('fit_fold_ids') == ['F1', 'F2']
              and type(fit.get('first_issue_ns')) is int and type(fit.get('last_issue_ns')) is int
              and _FOLDS['F1'][0] <= fit['first_issue_ns'] < _FOLDS['F1'][1]
              and _FOLDS['F2'][0] <= fit['last_issue_ns'] < _FOLDS['F2'][1]
              and type(fit.get('NN_forwards')) is int and fit['NN_forwards'] == 0
              and type(fit.get('NN_parameter_updates')) is int and fit['NN_parameter_updates'] == 0, 'FITTED_META_SCOPE')
    return side, weights, bias


def _require_logits(logits, descriptor):
    calibration._logits(logits)
    _need(len(logits['side_logits']) == descriptor['score']['rows']
          and all(_array_sha(logits[k]) == descriptor['logit_sha256'][k] for k in _KEYS), 'AUTHENTIC_WHOLE_FOLD_LOGITS')


def _population(value, pair):
    fields = {'candidate_logits', 'control_logits', 'truth', 'masks', 'issue_ns', 'source_rows', 'target_start_ns'}
    _need(type(value) is dict and set(value) == fields, 'POPULATION_FIELDS')
    for key, role in (('candidate_logits', 'candidate'), ('control_logits', 'control')):
        _require_logits(value[key], pair[role])
    score = pair['candidate']['score']; n = score['rows']; shape = (n, 5)
    issue, source, starts = value['issue_ns'], value['source_rows'], value['target_start_ns']
    _need(isinstance(issue, np.ndarray) and issue.dtype == np.int64 and issue.shape == (n,)
          and np.all(np.diff(issue) > 0) and np.all(issue % TICK_NS == 0)
          and np.all((issue >= score['lower_ns']) & (issue < score['upper_ns'])), 'EXACT_OOF_SCORE_CLOCK')
    _need(isinstance(source, np.ndarray) and source.dtype == np.int64 and source.shape == (n,)
          and np.all(source >= 0) and np.all(np.diff(source) > 0), 'SOURCE_ROW_AXIS')
    _need(isinstance(starts, np.ndarray) and starts.dtype == np.int64 and starts.shape == shape, 'TARGET_START_AXIS')
    present = starts >= 0
    _need(np.all(starts[~present] == -1) and np.all(starts[present] % TICK_NS == 0)
          and np.all(starts[present] >= np.broadcast_to(issue[:, None], shape)[present]), 'FULLY_FUTURE_TARGET_OR_EXACT_ABSENT')
    truth, masks = value['truth'], value['masks']
    _need(type(truth) is dict and set(truth) == {'side_up', 'activity'} and type(masks) is dict
          and set(masks) == {'side', 'activity'} and all(isinstance(a, np.ndarray) and a.dtype == np.bool_
              and a.shape == shape for group in (truth, masks) for a in group.values()), 'TRUTH_AND_OWN_MASKS')
    _need(not np.any(masks['side'] & ~(masks['activity'] & truth['activity']))
          and np.all(starts[masks['activity']] >= np.broadcast_to(issue[:, None], shape)[masks['activity']]), 'UNKNOWN_SIDE_NEVER_FLAT')
    actual = {'issue_ns_sha256': _array_sha(issue), 'source_rows_sha256': _array_sha(source),
              'target_start_ns_sha256': _array_sha(starts), 'side_mask_sha256': _array_sha(masks['side']),
              'activity_mask_sha256': _array_sha(masks['activity']), 'side_up_sha256': _array_sha(truth['side_up']),
              'activity_sha256': _array_sha(truth['activity'])}
    _need(all(actual[k] == score[k] for k in actual), 'PAIRED_AXES_TRUTH_MASK_DIGESTS')
    return value


def fit_model(*, training_manifest, training_manifest_ref, populations):
    """Exactly one F1/F2 fit; unchanged same-mask solvers, no NN operation."""
    model = identity_model(training_manifest=training_manifest, training_manifest_ref=training_manifest_ref)
    manifest = model['provenance']['training_manifest']
    _need(type(populations) is dict and set(populations) == {'F1', 'F2'}, 'EXACT_F1_F2_POPULATIONS')
    data = [_population(populations[p['fold_id']], p) for p in manifest['pairs']]
    logits = {k: np.concatenate([p['candidate_logits'][k] for p in data]) for k in _KEYS}
    truth = {k: np.concatenate([p['truth'][k] for p in data]) for k in ('side_up', 'activity')}
    masks = {k: np.concatenate([p['masks'][k] for p in data]) for k in ('side', 'activity')}
    issue = np.concatenate([p['issue_ns'] for p in data]); _need(np.all(np.diff(issue) > 0), 'ORDERED_META_CLOCK')
    offsets, weights, biases = [], [], []; support, side_info, activity_info = {}, {}, {}
    x = logits['activity_logits'].astype(np.float64)
    for j, tf in enumerate(TIMEFRAMES):
        support[tf] = {}
        for task, label in (('side', 'side_up'), ('activity', 'activity')):
            y = truth[label][masks[task][:, j], j]; positive = int(y.sum()); negative = len(y) - positive
            _need(positive > 0 and negative > 0, 'META_TWO_CLASSES_' + task + '_' + tf)
            support[tf][task] = {'known': len(y), 'positive': positive, 'negative': negative}
        take = masks['side'][:, j]
        offset, info = calibration._fit_side(logits['side_logits'][take, j].astype(np.float64), truth['side_up'][take, j])
        offsets.append(offset); side_info[tf] = info
        take = masks['activity'][:, j]
        theta, info = calibration._fit_activity(x[take], truth['activity'][take, j], j)
        weights.append(theta[:5].tolist()); biases.append(float(theta[5])); activity_info[tf] = info
    model.pop('model_sha256'); model['parameters'] = {'side_offsets': offsets, 'activity_weights': weights, 'activity_bias': biases}
    model['fit'] = {'status': 'CONVERGED_OOF_META_TRAIN_ONLY', 'config': dict(calibration.FIT_CONFIG),
        'OOF_rows': len(issue), 'fit_fold_ids': ['F1', 'F2'], 'first_issue_ns': int(issue[0]), 'last_issue_ns': int(issue[-1]),
        'issue_ns_sha256': _array_sha(issue), 'logit_sha256': {k: _array_sha(v) for k, v in logits.items()},
        'mask_sha256': {k: _array_sha(v) for k, v in masks.items()},
        'support': support, 'side_diagnostics': side_info, 'activity_diagnostics': activity_info,
        'NN_forwards': 0, 'NN_parameter_updates': 0}
    result = {**model, 'model_sha256': _sha(model)}; _parameters(result)
    return result


def _apply_calibration(model, logits, parameters):
    side, weights, bias = parameters
    raw_side, raw_activity = calibration._logits(logits); x = raw_activity.astype(np.float64)
    if np.array_equal(side, np.zeros(5)) and np.array_equal(weights, np.eye(5)) and np.array_equal(bias, np.zeros(5)):
        return {'side_logits': raw_side.astype(np.float64, copy=True), 'activity_logits': x.copy()}
    return {'side_logits': raw_side.astype(np.float64) + side,
            'activity_logits': np.column_stack([calibration._linear(x, weights[j], bias[j]) for j in range(5)])}



def apply_meta_fit(model, *, populations):
    """Own full F1/F2 identity/postfit readout; no evaluation-fold substitution."""
    parameters = _parameters(model); manifest = model['provenance']['training_manifest']
    _need(type(populations) is dict and set(populations) == {'F1', 'F2'}, 'EXACT_F1_F2_POPULATIONS')
    result = {}
    for pair in manifest['pairs']:
        fold = pair['fold_id']; data = _population(populations[fold], pair)
        calibrated = _apply_calibration(model, data['candidate_logits'], parameters)
        pooled = {'side_logits': calibrated['side_logits'].copy(),
                  'activity_logits': pool._pool_logits(data['control_logits']['activity_logits'], calibrated['activity_logits'])}
        _need(all(np.isfinite(v).all() for group in (calibrated, pooled) for v in group.values()), 'META_READOUT_NONFINITE')
        result[fold] = {'calibrated': calibrated, 'pooled': pooled}
    return result


def apply_calibration(model, *, candidate_logits, prediction_context):
    parameters = _parameters(model); context = _context(prediction_context, model)
    _require_logits(candidate_logits, context['pair']['candidate'])
    result = _apply_calibration(model, candidate_logits, parameters)
    _need(all(np.isfinite(v).all() for v in result.values()), 'CALIBRATED_NONFINITE')
    return result


def apply_pool(model, *, candidate_logits, control_logits, prediction_context):
    parameters = _parameters(model); context = _context(prediction_context, model)
    _require_logits(candidate_logits, context['pair']['candidate']); _require_logits(control_logits, context['pair']['control'])
    calibrated = _apply_calibration(model, candidate_logits, parameters)
    result = {'side_logits': calibrated['side_logits'],
              'activity_logits': pool._pool_logits(control_logits['activity_logits'], calibrated['activity_logits'])}
    _need(all(np.isfinite(v).all() for v in result.values()), 'POOLED_NONFINITE')
    return result
