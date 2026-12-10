"""One fixed Fold2 non-GC S/F plus auxiliary M5 high/low TRAIN loss."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import torch

from gx1.contracts.market_state_ta_integrated_model_v1 import masked_structure_hit_sums
from gx1.contracts.market_state_native_m5_targets_v1 import TIMEFRAMES, contract as native_target_contract

STRUCTURE_WEIGHT = 0.25
FUTURE_WEIGHT = 1.0


def contract() -> dict:
    from gx1.contracts.market_state_time_query_native_F_objective_v1 import contract as dual_loss_contract
    base = dual_loss_contract(ta_only=True, dedicated_m5_side=True,
        dedicated_non_m5_side=True, dedicated_tf_activity=True,
        direct_tf_hidden=True, m5_equal_observation=True, fold_id=2)
    value = {
        'schema_version': 'gx1_ta_integrated_fold2_objective_v1',
        'role': 'research_only_no_fit_or_trade_authority',
        'S_F_loss_contract_sha256': base['contract_sha256'],
        'S_F': 'existing_five_TF_activity_and_known_conditional_side_masks_with_fold2_M5_equal_observation',
        'F_weight': FUTURE_WEIGHT,
        'structure_targets': ['next_high_hits_frozen_high', 'next_low_hits_frozen_low'],
        'structure_unknowns': 'masked_zero_gradient_no_imputed_negative_or_flat',
        'structure_loss': 'mean_observed_high_BCE_plus_mean_observed_low_BCE_divided_by_two_per_batch',
        'structure_weight': STRUCTURE_WEIGHT,
        'total': 'S_F_loss_plus_structure_weight_times_structure_loss',
        'test_data_used': False,
    }
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return {**value, 'contract_sha256': hashlib.sha256(raw).hexdigest()}


def integrated_loss(*, model_output: dict, state_truth: dict, future_truth: dict,
                    state_query_k: torch.Tensor, structure_hit: np.ndarray,
                    structure_observed: np.ndarray) -> dict:
    from gx1.contracts.market_state_time_query_model_v2 import factorized_log_probabilities
    from gx1.contracts.market_state_time_query_native_F_objective_v1 import combined_loss
    if not (type(model_output) is dict and set(model_output) == {
            'state_activity_side_logits', 'state_log_probs',
            'future_activity_side_logits', 'future_log_probs',
            'm5_structure_hit_logits'}):
        raise ValueError('TA_INTEGRATED_LOSS_MODEL_OUTPUT')
    raw = model_output['m5_structure_hit_logits']
    for task in ('state', 'future'):
        logits = model_output[task + '_activity_side_logits']
        log_probs = model_output[task + '_log_probs']
        if not (isinstance(logits, torch.Tensor) and logits.dtype == torch.float32
                and logits.ndim == 3 and logits.shape[1:] == (5, 2)
                and isinstance(log_probs, torch.Tensor)
                and log_probs.shape == (logits.shape[0], 5, 3)
                and log_probs.device == logits.device
                and torch.equal(log_probs, factorized_log_probabilities(logits))):
            raise ValueError('TA_INTEGRATED_LOSS_FACTOR_PROBABILITIES')
    if not (isinstance(raw, torch.Tensor) and raw.dtype == torch.float32
            and raw.ndim == 2 and raw.shape[1] == 2
            and isinstance(structure_hit, np.ndarray)
            and isinstance(structure_observed, np.ndarray)
            and structure_hit.dtype == structure_observed.dtype == np.bool_
            and structure_hit.shape == structure_observed.shape == tuple(raw.shape)
            and bool(np.all(~structure_hit | structure_observed))):
        raise ValueError('TA_INTEGRATED_LOSS_STRUCTURE')
    sf = combined_loss(state_raw=model_output['state_activity_side_logits'],
        future_raw=model_output['future_activity_side_logits'],
        state_truth=state_truth, future_truth=future_truth,
        state_query_k=state_query_k, future_weight=FUTURE_WEIGHT,
        ta_only=True, dedicated_m5_side=True, dedicated_non_m5_side=True,
        dedicated_tf_activity=True, direct_tf_hidden=True,
        m5_equal_observation=True, fold_id=2)
    structure = masked_structure_hit_sums(raw,
        torch.from_numpy(structure_hit).to(device=raw.device),
        torch.from_numpy(structure_observed).to(device=raw.device))
    per_side = structure['loss_sums'] / structure['observed_counts'].clamp(min=1)
    auxiliary = per_side.mean()
    total = sf['loss'] + STRUCTURE_WEIGHT * auxiliary
    if not bool(torch.isfinite(total)):
        raise ValueError('TA_INTEGRATED_LOSS_NONFINITE')
    return {'loss': total, 'S_F_loss': sf['loss'], 'structure_loss': auxiliary,
            'structure_loss_per_side': per_side,
            'structure_observed_counts': structure['observed_counts'],
            'state_per_tf_counts': sf['state']['per_tf_counts'],
            'future_per_tf_counts': sf['future']['per_tf_counts'],
            'skip_update': sf['skip_update'] and not bool(structure['observed_counts'].any()),
            'contract_sha256': contract()['contract_sha256']}


def _native_target_spec(target_contract):
    if target_contract is None:
        return None
    from gx1.contracts.market_state_native_m5_targets_v1 import require_noise_margin_dataset_contract
    return require_noise_margin_dataset_contract(target_contract)


def _native_noise_class_fields(spec):
    identity={'class_order':spec['class_order'],'class_names':spec['class_names']}
    raw=json.dumps(identity,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    return {'class_names':list(spec['class_names']),'class_names_sha256':hashlib.sha256(raw).hexdigest()}


def _native_label_field(task,target_contract):
    return task+'_sign' if target_contract is None else target_contract['tasks'][task]['sign']


def native_bar_objective_contract(*,target_contract=None):
    value = {
        'schema_version': 'gx1_native_m5_bar_direction_objective_v1',
        'target_contract_sha256': native_target_contract()['contract_sha256'],
        'timeframes': list(TIMEFRAMES), 'class_order': [-1, 0, 1],
        'close_mask': 'target_present_and_mature_and_observed_previous',
        'open_prediction_mask': 'close_mask_and_not_open_known_at_issue',
        'known_open': 'reported_as_observed_context_separately_no_prediction_credit',
        'loss': 'unweighted_cross_entropy_sum_over_predictive_cells_divided_by_predictive_count',
        'aggregation': 'per_comparison_per_TF_loss_sums_and_counts_before_division',
        'scores': 'same_masks_three_class_log_loss_Brier_confusion_and_unique_target_rows',
        'future_metadata_as_model_input': False,
    }
    spec=_native_target_spec(target_contract)
    if spec is not None:
        value.update(schema_version='gx1_native_m5_bar_noise_margin_objective_v1',
            target_contract_sha256=spec['contract_sha256'],raw_target_contract_sha256=spec['raw_target_contract_sha256'],
            close_mask=spec['tasks']['close']['eligible'],open_prediction_mask=spec['tasks']['open']['eligible'],
            known_open='noise_open_known_and_raw_open_known_at_issue_observed_context_only',
            target_contract=spec,**_native_noise_class_fields(spec))
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return {**value, 'contract_sha256': hashlib.sha256(raw).hexdigest()}


def _native_truth(truth, *, rows, fold_upper_ns, target_contract_sha256,target_contract=None):
    def need(ok, reason):
        if not bool(ok):
            raise ValueError('NATIVE_BAR_OBJECTIVE_' + reason)
    if target_contract is not None:
        spec=_native_target_spec(target_contract)
        need(target_contract_sha256==spec['contract_sha256'],'NOISE_TARGET_CONTRACT')
        raw_masks=_native_truth(truth,rows=rows,fold_upper_ns=fold_upper_ns,
            target_contract_sha256=spec['raw_target_contract_sha256'])
        return _native_noise_truth(truth,rows=rows,raw_masks=raw_masks,spec=spec)
    need(target_contract_sha256 == native_target_contract()['contract_sha256'],
         'TARGET_CONTRACT')
    need(type(truth) is dict and type(fold_upper_ns) is int and fold_upper_ns > 0, 'TRUTH')
    shape = (rows, len(TIMEFRAMES))
    for key in ('target_present', 'observed_previous', 'mature', 'eligible', 'open_known_at_issue'):
        need(isinstance(truth.get(key), np.ndarray) and truth[key].dtype == np.bool_
             and truth[key].shape == shape, 'MASK_' + key)
    for key in ('open_sign', 'close_sign'):
        need(isinstance(truth.get(key), np.ndarray) and truth[key].dtype == np.int8
             and truth[key].shape == shape and np.isin(truth[key], (-1, 0, 1)).all(),
             'SIGN_' + key)
    for key in ('target_row', 'validity_ns'):
        need(isinstance(truth.get(key), np.ndarray) and truth[key].dtype == np.int64
             and truth[key].shape == shape, 'AXIS_' + key)
    issues = truth.get('issue_ns')
    need(isinstance(issues, np.ndarray) and issues.dtype == np.int64
         and issues.shape == (rows,) and np.all(issues > 0)
         and np.all(issues < fold_upper_ns) and np.all(issues % 300_000_000_000 == 0)
         and fold_upper_ns % 300_000_000_000 == 0, 'ISSUE_AXIS')
    present, mature = truth['target_present'], truth['mature']
    need(np.all(truth['validity_ns'][present] % 300_000_000_000 == 0)
         and np.all(truth['validity_ns'][present] > np.broadcast_to(issues[:, None], shape)[present])
         and np.array_equal(mature, present & (truth['validity_ns'] < fold_upper_ns))
         and np.array_equal(truth['eligible'], mature & truth['observed_previous'])
         and np.array_equal(truth['target_row'] >= 0, mature)
         and not np.any(truth['open_known_at_issue'] & ~present), 'OBSERVABILITY')
    return {'close': truth['eligible'],
            'open': truth['eligible'] & ~truth['open_known_at_issue'],
            'open_known': truth['eligible'] & truth['open_known_at_issue']}


def native_bar_direction_loss(*, model_output, truth, fold_upper_ns, target_contract_sha256,target_contract=None):
    if not (type(model_output) is dict and set(model_output) == {'open_logits', 'close_logits'}):
        raise ValueError('NATIVE_BAR_OBJECTIVE_OUTPUT')
    logits = model_output['close_logits']
    if not (isinstance(logits, torch.Tensor) and logits.dtype == torch.float32
            and logits.ndim == 3 and logits.shape[0] > 0 and logits.shape[1:] == (len(TIMEFRAMES), 3)):
        raise ValueError('NATIVE_BAR_OBJECTIVE_LOGITS')
    masks = _native_truth(truth, rows=len(logits), fold_upper_ns=fold_upper_ns,
                          target_contract_sha256=target_contract_sha256,target_contract=target_contract)
    sums, counts = {}, {}
    for name in ('open', 'close'):
        raw = model_output[name + '_logits']
        if not (isinstance(raw, torch.Tensor) and raw.shape == logits.shape
                and raw.dtype == torch.float32 and raw.device == logits.device
                and bool(torch.isfinite(raw).all())):
            raise ValueError('NATIVE_BAR_OBJECTIVE_LOGITS')
        labels = torch.as_tensor(truth[_native_label_field(name,target_contract)].astype(np.int64) + 1, device=raw.device)
        mask = torch.as_tensor(masks[name], device=raw.device)
        cells = torch.nn.functional.cross_entropy(
            raw.reshape(-1, 3), labels.reshape(-1), reduction='none').reshape(labels.shape)
        sums[name] = torch.where(mask, cells, 0.0).sum(dim=0)
        counts[name] = mask.sum(dim=0)
    total_count = counts['open'].sum() + counts['close'].sum()
    total_sum = sums['open'].sum() + sums['close'].sum()
    if not bool(torch.isfinite(total_sum)):
        raise ValueError('NATIVE_BAR_OBJECTIVE_NONFINITE')
    return {'loss': total_sum / total_count.clamp(min=1),
            'loss_sums': sums, 'counts': counts, 'skip_update': not bool(total_count),
            'contract_sha256': native_bar_objective_contract(target_contract=target_contract)['contract_sha256']}


def native_bar_direction_score_sums(*, model_output, truth, fold_upper_ns,
                                    target_contract_sha256,target_contract=None):
    """Add proper-score sums on the same predictive cells used by the loss."""
    if not (type(model_output) is dict and set(model_output) == {'open_logits', 'close_logits'}):
        raise ValueError('NATIVE_BAR_OBJECTIVE_OUTPUT')
    raw_by_task = {}
    for name in ('open', 'close'):
        raw = model_output[name + '_logits']
        raw = raw.detach().cpu().numpy() if isinstance(raw, torch.Tensor) else np.asarray(raw)
        if not (raw.dtype == np.float32 and raw.ndim == 3 and raw.shape[0] > 0
                and raw.shape[1:] == (len(TIMEFRAMES), 3) and np.isfinite(raw).all()):
            raise ValueError('NATIVE_BAR_OBJECTIVE_LOGITS')
        raw_by_task[name] = raw
    if raw_by_task['open'].shape != raw_by_task['close'].shape:
        raise ValueError('NATIVE_BAR_OBJECTIVE_LOGITS')
    masks = _native_truth(truth, rows=len(raw_by_task['close']), fold_upper_ns=fold_upper_ns,
                          target_contract_sha256=target_contract_sha256,target_contract=target_contract)
    report = {}
    for name, mask in masks.items():
        task = 'close' if name == 'close' else 'open'
        logits = raw_by_task[task].astype(np.float64)
        shifted = logits - logits.max(axis=2, keepdims=True)
        log_probs = shifted - np.log(np.exp(shifted).sum(axis=2, keepdims=True))
        probs = np.exp(log_probs)
        labels = truth[_native_label_field(task,target_contract)].astype(np.int64) + 1
        task_report = {}
        for j, tf in enumerate(TIMEFRAMES):
            selected = mask[:, j]
            target = labels[selected, j]
            predictions = logits[selected, j].argmax(axis=1)
            confusion = np.zeros((3, 3), dtype=np.int64)
            np.add.at(confusion, (target, predictions), 1)
            one_hot = np.eye(3)[target]
            maximum = logits[selected, j].max(axis=1, keepdims=True)
            tied = (logits[selected, j] == maximum).sum(axis=1) > 1
            task_report[tf] = {
                'count': int(selected.sum()),
                'unique_target_rows': int(np.unique(truth['target_row'][selected, j]).size),
                'log_loss_sum': float(-log_probs[selected, j, target].sum()),
                'brier_sum': float(np.square(probs[selected, j] - one_hot).sum()),
                'confusion_truth_by_prediction': confusion.tolist(),
                'max_logit_ties': int(tied.sum()),
            }
        report[name] = task_report
    return {**(_native_noise_class_fields(_native_target_spec(target_contract)) if target_contract is not None else {}),
            'schema_version': ('gx1_native_m5_bar_noise_margin_score_sums_v1' if target_contract is not None else 'gx1_native_m5_bar_direction_score_sums_v1'),
            'contract_sha256': native_bar_objective_contract(target_contract=target_contract)['contract_sha256'],
            'class_order': [-1, 0, 1], 'open_known_role': 'observed_context_diagnostic',
            'per_task': report}


def _native_prior_seal(value):
    raw=json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    return {**value,'contract_sha256':hashlib.sha256(raw).hexdigest()}


def _native_prior_array_sha(arrays):
    digest=hashlib.sha256()
    for name,array in sorted(arrays.items()):
        value=np.ascontiguousarray(array)
        digest.update(json.dumps([name,value.dtype.str,list(value.shape)],separators=(',',':')).encode()+b'\0')
        digest.update(value.tobytes())
    return digest.hexdigest()


def native_bar_train_prior_contract(*,target_contract=None):
    value={'schema_version':'gx1_native_m5_train_threeclass_prior_contract_v1',
        'target_contract_sha256':native_target_contract()['contract_sha256'],
        'objective_contract_sha256':native_bar_objective_contract(target_contract=target_contract)['contract_sha256'],
        'class_order':[-1,0,1],'timeframes':list(TIMEFRAMES),'pseudocount_per_class':1,
        'formula':'(TRAIN_predictive_issue_cell_class_count+1)/(TRAIN_predictive_issue_cell_count+3)',
        'fit_masks':'same_conditional_open_and_close_masks_as_native_bar_direction_loss',
        'known_open_role':'excluded_from_prior_fit_separate_observed_context_diagnostic',
        'zero_observation_cell':'explicit_unfitted_uniform_pseudocount_reference',
        'logits':'float32_log_probabilities_reused_by_existing_native_bar_direction_score_sums',
        'class_or_smoothing_selection_from_control':False}
    target_spec=_native_target_spec(target_contract)
    if target_spec is not None:
        value.update(schema_version='gx1_native_m5_noise_margin_train_threeclass_prior_contract_v1',
            target_contract_sha256=target_spec['contract_sha256'],target_contract=target_spec,
            fit_masks='same_per_task_noise_predictive_masks_as_native_bar_direction_loss',
            **_native_noise_class_fields(target_spec))
    return _native_prior_seal(value)


def require_native_bar_train_prior(value,*,target_contract=None):
    from gx1.contracts.entry_model_native_input_normalization_v1 import NATIVE_M5_TRAIN_FIT_CUTOFF_NS
    def need(ok,reason):
        if not bool(ok):raise ValueError('NATIVE_BAR_TRAIN_PRIOR_'+reason)
    def sha(text):
        return isinstance(text,str) and len(text)==64 and all(c in '0123456789abcdef' for c in text)
    keys={'schema_version','prior_contract_sha256','target_contract_sha256','objective_contract_sha256',
          'class_order','timeframes','fit_population','per_task','contract_sha256'}
    spec=native_bar_train_prior_contract(target_contract=target_contract)
    target_spec=_native_target_spec(target_contract)
    if target_spec is not None:keys|={'target_contract','class_names','class_names_sha256'}
    schema=('gx1_native_m5_noise_margin_train_threeclass_prior_v1' if target_spec is not None
            else 'gx1_native_m5_train_threeclass_prior_v1')
    need(type(value)is dict and set(value)==keys and value['schema_version']==schema,'SCHEMA')
    if target_spec is not None:
        need(all(value[key]==spec[key]for key in ('target_contract','class_names','class_names_sha256')),'NOISE_IDENTITY')
    need(value['prior_contract_sha256']==spec['contract_sha256']
        and value['target_contract_sha256']==spec['target_contract_sha256']
        and value['objective_contract_sha256']==spec['objective_contract_sha256']
        and value['class_order']==[-1,0,1] and value['timeframes']==list(TIMEFRAMES),'IDENTITY')
    population=value['fit_population']
    need(type(population)is dict and set(population)=={'scope','cutoff_ns','issue_rows','first_issue_ns',
        'last_issue_ns','issue_ns_sha256','truth_sha256'} and population['scope']=='TRAIN','POPULATION')
    need(type(population['cutoff_ns'])is int and 0<population['cutoff_ns']<=NATIVE_M5_TRAIN_FIT_CUTOFF_NS
        and population['cutoff_ns']%300_000_000_000==0 and type(population['issue_rows'])is int
        and population['issue_rows']>0 and type(population['first_issue_ns'])is int
        and type(population['last_issue_ns'])is int
        and 0<population['first_issue_ns']<=population['last_issue_ns']<population['cutoff_ns']
        and population['first_issue_ns']%300_000_000_000==population['last_issue_ns']%300_000_000_000==0
        and sha(population['issue_ns_sha256']) and sha(population['truth_sha256']),'TRAIN_CUTOFF_OR_AXIS')
    need(type(value['per_task'])is dict and set(value['per_task'])=={'open','close'},'TASKS')
    for task,cells in value['per_task'].items():
        need(type(cells)is dict and set(cells)==set(TIMEFRAMES),'TIMEFRAMES')
        for tf,cell in cells.items():
            need(type(cell)is dict and set(cell)=={'class_counts','count','unique_target_rows',
                'mask_sha256','population_sha256','probabilities','train_observations_available'},'CELL_SCHEMA')
            counts=cell['class_counts'];count=cell['count'];unique=cell['unique_target_rows']
            need(type(counts)is list and len(counts)==3 and all(type(n)is int and n>=0 for n in counts)
                and type(count)is int and count==sum(counts) and count<=population['issue_rows']
                and type(unique)is int and 0<=unique<=count and (unique>0)==(count>0)
                and type(cell['train_observations_available'])is bool
                and cell['train_observations_available']==(count>0)
                and sha(cell['mask_sha256']) and sha(cell['population_sha256']),'CELL_COUNTS')
            probabilities=cell['probabilities']
            need(type(probabilities)is list and len(probabilities)==3
                and all(type(p)is float and np.isfinite(p) and 0<p<=1 for p in probabilities)
                and probabilities==[(n+1)/(count+3)for n in counts],'FIXED_LAPLACE_ONE')
    expected=_native_prior_seal({k:v for k,v in value.items()if k!='contract_sha256'})
    need(value==expected,'HASH')
    return json.loads(json.dumps(value))


def fit_native_bar_train_prior(*,truth,fold_upper_ns,target_contract_sha256,target_contract=None):
    """Freeze one predefined threeclass reference on the exact TRAIN issue cells."""
    from gx1.contracts.entry_model_native_input_normalization_v1 import NATIVE_M5_TRAIN_FIT_CUTOFF_NS
    if (type(truth)is not dict or not isinstance(truth.get('issue_ns'),np.ndarray)
        or type(fold_upper_ns)is not int or not 0<fold_upper_ns<=NATIVE_M5_TRAIN_FIT_CUTOFF_NS):
        raise ValueError('NATIVE_BAR_TRAIN_PRIOR_TRAIN_CUTOFF_OR_AXIS')
    issues=truth['issue_ns'];rows=len(issues)
    if rows==0 or not np.all(np.diff(issues)>0):
        raise ValueError('NATIVE_BAR_TRAIN_PRIOR_ISSUE_ORDER')
    masks=_native_truth(truth,rows=rows,fold_upper_ns=fold_upper_ns,
                        target_contract_sha256=target_contract_sha256,target_contract=target_contract)
    target_spec=_native_target_spec(target_contract)
    per_task={}
    for task in ('open','close'):
        cells={}
        for j,tf in enumerate(TIMEFRAMES):
            mask=masks[task][:,j];sign=truth[_native_label_field(task,target_contract)][mask,j]
            counts=np.bincount(sign.astype(np.int64)+1,minlength=3).tolist();count=int(mask.sum())
            targets=truth['target_row'][mask,j]
            cells[tf]={'class_counts':counts,'count':count,'unique_target_rows':int(np.unique(targets).size),
                'mask_sha256':hashlib.sha256(np.ascontiguousarray(mask).tobytes()).hexdigest(),
                'population_sha256':_native_prior_array_sha({'issue_ns':issues[mask],'target_row':targets,'sign':sign}),
                'probabilities':[(n+1)/(count+3)for n in counts],
                'train_observations_available':count>0}
        per_task[task]=cells
    keys=('issue_ns','target_row','validity_ns','target_present','observed_previous','mature',
          'eligible','open_known_at_issue','open_sign','close_sign')
    extra={}
    if target_spec is not None:
        keys=target_spec['required_array_fields']
        extra={'target_contract':target_spec,**_native_noise_class_fields(target_spec)}
    prior=_native_prior_seal({**extra,'schema_version':('gx1_native_m5_noise_margin_train_threeclass_prior_v1'
        if target_spec is not None else 'gx1_native_m5_train_threeclass_prior_v1'),
        'prior_contract_sha256':native_bar_train_prior_contract(target_contract=target_contract)['contract_sha256'],
        'target_contract_sha256':target_contract_sha256,
        'objective_contract_sha256':native_bar_objective_contract(target_contract=target_contract)['contract_sha256'],
        'class_order':[-1,0,1],'timeframes':list(TIMEFRAMES),
        'fit_population':{'scope':'TRAIN','cutoff_ns':fold_upper_ns,'issue_rows':rows,
            'first_issue_ns':int(issues[0]),'last_issue_ns':int(issues[-1]),
            'issue_ns_sha256':hashlib.sha256(np.ascontiguousarray(issues).tobytes()).hexdigest(),
            'truth_sha256':_native_prior_array_sha({key:truth[key]for key in keys})},
        'per_task':per_task})
    return require_native_bar_train_prior(prior,target_contract=target_contract)


def native_bar_train_prior_logits(prior,*,rows,target_contract=None):
    """Constant frozen reference logits; never a learned model input."""
    prior=require_native_bar_train_prior(prior,target_contract=target_contract)
    if type(rows)is not int or rows<=0:raise ValueError('NATIVE_BAR_TRAIN_PRIOR_SCORE_ROWS')
    return {task+'_logits':np.broadcast_to(np.log(np.asarray([
        prior['per_task'][task][tf]['probabilities']for tf in TIMEFRAMES],np.float64)).astype(np.float32),
        (rows,len(TIMEFRAMES),3)).copy()for task in ('open','close')}


def _native_noise_truth(truth,*,rows,raw_masks,spec):
    def need(ok,reason):
        if not bool(ok):raise ValueError('NATIVE_BAR_OBJECTIVE_NOISE_'+reason)
    shape=(rows,len(TIMEFRAMES))
    need(set(spec['required_array_fields']).issubset(truth),'ARRAY_FIELDS')
    if 'noise_margin_contract' in truth:
        need(truth['noise_margin_contract']==spec['noise_margin_contract'],'PROJECTION_METADATA')
    for name,dtype in (('m5_count',np.int64),('source_gap',np.bool_),
        ('noise_margin_price',np.float64),('noise_atr14_asof',np.float64),
        ('noise_atr_asof_row',np.int64),('noise_atr_asof_available_ns',np.int64),
        *[(f'noise_{task}_{field}',dtype)for task in ('open','close')for field,dtype in
            (('delta',np.float64),('sign',np.int8),('known',np.bool_),('eligible',np.bool_))]):
        value=truth.get(name)
        need(isinstance(value,np.ndarray)and value.dtype==dtype and value.shape==shape,'HEADER_'+name)
    need((truth['m5_count']>=0).all(),'M5_COUNTS')
    atr=truth['noise_atr14_asof'];margin=truth['noise_margin_price']
    at=truth['noise_atr_asof_row'];available=truth['noise_atr_asof_available_ns']
    present=at>=0
    need((at>=-1).all()and np.array_equal(available>=0,present)
        and (available[~present]==-1).all()and np.isnan(atr[~present]).all()
        and (available[present]<=np.broadcast_to(truth['issue_ns'][:,None],shape)[present]).all()
        and (available[present]%300_000_000_000==0).all(),'ATR_ASOF')
    need((np.isnan(atr)|(np.isfinite(atr)&(atr>=0))).all(),'ATR_DOMAIN')
    with np.errstate(over='ignore',invalid='ignore'):
        expected_margin=atr*spec['noise_margin_contract']['margin_atr']
    margin_known=np.isfinite(expected_margin)&(expected_margin>=0)
    expected_margin=np.where(margin_known,expected_margin,np.nan)
    need(np.array_equal(margin,expected_margin,equal_nan=True),'MARGIN_VALUES')
    masks={}
    for task in ('open','close'):
        fields=spec['tasks'][task];delta=truth['noise_'+task+'_delta']
        known=truth[fields['known']];eligible=truth[fields['eligible']];sign=truth[fields['sign']]
        endpoints=raw_masks['close'];finite=np.isfinite(delta);zero=delta==0
        need(np.isnan(delta[~endpoints]).all(),'IMMATURE_DELTA_'+task)
        need(np.array_equal(np.sign(delta[endpoints&finite]).astype(np.int8),
            truth[task+'_sign'][endpoints&finite]),'RAW_DELTA_SIGN_'+task)
        expected_known=endpoints&finite&(zero|margin_known)
        expected_eligible=expected_known if task=='close'else expected_known&~truth['open_known_at_issue']
        expected_sign=np.zeros(shape,np.int8)
        directional=expected_known&~zero&(np.abs(delta)>=margin)
        expected_sign[directional]=np.sign(delta[directional]).astype(np.int8)
        need(np.array_equal(known,expected_known)and np.array_equal(eligible,expected_eligible),'MASKS_'+task)
        need(np.array_equal(sign,expected_sign),'SIGNS_'+task)
        masks[task]=eligible
    masks['open_known']=truth[spec['tasks']['open']['known']]&truth['open_known_at_issue']
    return masks


# Opt-in fully-future state algebra. Existing raw/noise objectives are unchanged.
def _native_future_state_need(ok, reason):
    if not bool(ok):
        raise ValueError('NATIVE_FUTURE_STATE_' + reason)


_PROVIDER_HLC_SCHEMA = 'gx1_native_m5_fully_future_state_dataset_v2_provider_hlc'
from gx1.contracts.native_future_state_provider_hlc_v1 import ALL_TF_SCHEMA as _ALL_TF_PROVIDER_HLC_SCHEMA
_PROVIDER_HLC_SCHEMAS = (_PROVIDER_HLC_SCHEMA, _ALL_TF_PROVIDER_HLC_SCHEMA)


def _native_future_state_spec(target_contract):
    if type(target_contract) is dict and target_contract.get('schema_version') in _PROVIDER_HLC_SCHEMAS:
        from gx1.contracts.native_future_state_provider_hlc_v1 import require_future_state_observation_contract
        return require_future_state_observation_contract(target_contract)
    from gx1.contracts.market_state_native_m5_targets_v1 import require_fully_future_state_contract
    spec = require_fully_future_state_contract(target_contract)
    _native_future_state_need(spec['schema_version'] ==
        'gx1_native_m5_fully_future_state_dataset_v1', 'TARGET_CONTRACT')
    return spec


def native_future_state_objective_contract(*, target_contract, training_objective=None):
    _native_future_state_need(training_objective is None or (type(training_objective) is str
        and training_objective == 'M5_side_mean'), 'TRAINING_OBJECTIVE')
    spec = _native_future_state_spec(target_contract)
    value = {
        'schema_version': 'gx1_native_m5_fully_future_state_objective_v1',
        'target_contract_sha256': spec['contract_sha256'],
        'timeframes': list(TIMEFRAMES), 'class_order': ['DOWN', 'FLAT', 'UP'],
        'primitive_logit_order': ['ACTIVE', 'UP_GIVEN_ACTIVE'],
        'factorization': {'DOWN': 'active*(1-up_given_active)',
                          'FLAT': '1-active', 'UP': 'active*up_given_active'},
        'loss': 'sum_known_activity_BCE_plus_certified_side_BCE_divided_by_known_activity_count',
        'unknown_side': 'exact_zero_direct_side_logit_and_free_side_head_parameter_gradient',
        'unknown_storage': 'false_values_behind_false_masks_are_never_labels',
        'score': 'activity_and_certified_conditional_side_binary_proper_scores_and_partial_LL',
        'threeclass_score': 'only_known_FLAT_or_certified_side_singletons',
        'empty_support': 'zero_loss_anchored_to_both_logits_skip_update',
        'future_target_metadata_as_forward_input': False,
        'role': 'research_only_no_training_or_trading_authority',
    }
    if training_objective is not None:
        legacy = _native_prior_seal(value)['contract_sha256']
        value.update(schema_version='gx1_native_m5_primary_side_mean_objective_v1',
            training_objective=training_objective,
            loss='known_M5_side_BCE_mean_plus_other_nine_known_BCE_sums_over_known_activity_count',
            primary_task='side.M5', primary_denominator='max(certified_M5_side_known_count,1)',
            auxiliary_denominator='max(all_TF_known_activity_count,1)',
            zero_primary_support='graph_connected_zero_M5_side_term_and_gradient_other_supported_terms_continue',
            skip_update='only_zero_all_TF_known_activity_count',
            legacy_prior_and_score_objective_contract_sha256=legacy)
    return _native_prior_seal(value)


def _native_future_state_output(model_output):
    need = _native_future_state_need
    need(type(model_output) is dict and set(model_output) ==
         {'activity_logits', 'side_logits'}, 'OUTPUT')
    activity = model_output['activity_logits']
    need(isinstance(activity, torch.Tensor) and activity.dtype == torch.float32
         and activity.ndim == 2 and activity.shape[0] > 0
         and activity.shape[1] == len(TIMEFRAMES), 'LOGITS')
    side = model_output['side_logits']
    need(isinstance(side, torch.Tensor) and side.dtype == torch.float32
         and side.shape == activity.shape and side.device == activity.device
         and bool(torch.isfinite(activity).all()) and bool(torch.isfinite(side).all()), 'LOGITS')
    return activity, side


def native_future_state_log_probabilities(*, model_output, target_contract):
    """One factorization for output, partial likelihood and proper scores."""
    _native_future_state_spec(target_contract)
    activity, side = _native_future_state_output(model_output)
    f = torch.nn.functional.logsigmoid
    result = torch.stack((f(activity) + f(-side), f(-activity),
                          f(activity) + f(side)), dim=-1)
    _native_future_state_need(bool(torch.isfinite(result).all()), 'NONFINITE_PROBABILITIES')
    return result


def _native_future_state_truth(truth, *, rows, fold_upper_ns, target_contract):
    spec = _native_future_state_spec(target_contract)
    need = _native_future_state_need
    tick = 300_000_000_000
    need(type(truth) is dict and type(fold_upper_ns) is int
         and fold_upper_ns > 0 and fold_upper_ns % tick == 0, 'TRUTH')
    shape = (rows, len(TIMEFRAMES))
    issues = truth.get('issue_ns')
    need(isinstance(issues, np.ndarray) and issues.dtype == np.int64
         and issues.shape == (rows,) and np.all(issues > 0)
         and np.all(issues < fold_upper_ns) and np.all(issues % tick == 0), 'ISSUE_AXIS')
    for name in ('target_start_ns', 'validity_ns'):
        value = truth.get(name)
        need(isinstance(value, np.ndarray) and value.dtype == np.int64
             and value.shape == shape, 'AXIS_' + name)
    for name in ('target_present', 'mature', 'nominal_complete', 'activity_known',
                 'activity', 'side_known', 'side_up', 'state_window_complete', 'partial_range_active'):
        value = truth.get(name)
        need(isinstance(value, np.ndarray) and value.dtype == np.bool_
             and value.shape == shape, 'MASK_' + name)
    present, mature = truth['target_present'], truth['mature']
    starts, validity = truth['target_start_ns'], truth['validity_ns']
    duration = np.asarray([spec['tf_duration_ns'][tf] for tf in TIMEFRAMES], np.int64)
    origin = np.asarray([spec['tf_origin_ns'][tf] for tf in TIMEFRAMES], np.int64)
    expected_origin = np.broadcast_to(origin, shape)
    expected_duration = np.broadcast_to(duration, shape)
    issue_grid = np.broadcast_to(issues[:, None], shape)
    need(np.all(starts[~present] == -1) and np.all(validity[~present] == -1)
         and np.all(starts[present] >= issue_grid[present])
         and np.all(starts[present] % tick == 0)
         and np.all((starts[present] - expected_origin[present]) % expected_duration[present] == 0)
         and np.all(validity[present] > starts[present])
         and np.all(validity[present] - starts[present] == expected_duration[present])
         and np.array_equal(mature, present & (validity < fold_upper_ns))
         and not np.any(truth['nominal_complete'] & ~present), 'OBSERVABILITY')
    known, active = truth['activity_known'], truth['activity']
    side_known, side_up = truth['side_known'], truth['side_up']
    complete, partial = truth['state_window_complete'], truth['partial_range_active']
    if spec['schema_version'] == _ALL_TF_PROVIDER_HLC_SCHEMA:
        return _all_tf_provider_hlc_state_masks(truth, shape=shape)
    if spec['schema_version'] == _PROVIDER_HLC_SCHEMA:
        return _provider_hlc_state_masks(truth, shape=shape)
    need(not np.any(complete & ~mature)
         and not np.any((truth['nominal_complete'] & mature) & ~complete)
         and not np.any(known & ~(mature & (complete | partial)))
         and not np.any(partial & ~(mature & known & active & ~complete & ~side_known))
         and not np.any(active & ~known)
         and not np.any(side_known & ~(known & active & complete))
         and not np.any(side_up & ~side_known), 'STATE_MASKS')
    return {'activity': known, 'side': side_known,
            'singleton': (known & ~active) | side_known}


def _provider_hlc_state_masks(truth, *, shape):
    from gx1.contracts.native_future_state_provider_hlc_v1 import require_provider_hlc_certificate_ref
    need = _native_future_state_need
    require_provider_hlc_certificate_ref(truth.get('target_observation_certificate_ref'))
    for name in ('provider_hlc_observed', 'state_hlc_observed'):
        value = truth.get(name)
        need(isinstance(value, np.ndarray) and value.dtype == np.bool_ and value.shape == shape, 'MASK_' + name)
    provider, observed = truth['provider_hlc_observed'], truth['state_hlc_observed']
    mature, complete, partial = truth['mature'], truth['state_window_complete'], truth['partial_range_active']
    known, active, side, up = truth['activity_known'], truth['activity'], truth['side_known'], truth['side_up']
    need(not np.any(provider[:, :-1]) and not np.any(provider & ~mature)
         and np.array_equal(observed, complete | provider), 'PROVIDER_HLC_OBSERVABILITY')
    need(not np.any(complete & ~mature)
         and not np.any((truth['nominal_complete'] & mature) & ~complete)
         and not np.any(known & ~(mature & (observed | partial)))
         and not np.any(partial & ~(mature & known & active & ~complete))
         and not np.any(active & ~known)
         and not np.any(side & ~(known & active & observed))
         and not np.any(up & ~side), 'STATE_MASKS')
    return {'activity': known, 'side': side, 'singleton': (known & ~active) | side}


def native_future_state_truth_sha256(truth, *, target_contract):
    """V1 identity is unchanged; V2 also binds HLC facts and certificate metadata."""
    spec = _native_future_state_spec(target_contract)
    keys = ('issue_ns', 'target_start_ns', 'validity_ns', 'target_present', 'mature',
            'nominal_complete', 'state_window_complete', 'partial_range_active',
            'activity_known', 'activity', 'side_known', 'side_up')
    if spec['schema_version'] not in _PROVIDER_HLC_SCHEMAS:
        return _native_prior_array_sha({key: truth[key] for key in keys})
    from gx1.contracts.native_future_state_provider_hlc_v1 import require_provider_hlc_certificate_ref
    if spec['schema_version'] == _ALL_TF_PROVIDER_HLC_SCHEMA:
        from gx1.contracts.native_future_state_provider_hlc_v1 import require_all_tf_provider_hlc_certificate_ref
        certificate = require_all_tf_provider_hlc_certificate_ref(truth.get('target_observation_certificate_ref'))
    else:
        certificate = require_provider_hlc_certificate_ref(truth.get('target_observation_certificate_ref'))
    keys += ('provider_hlc_observed', 'state_hlc_observed')
    return _native_prior_seal({'schema_version': 'gx1_native_future_state_provider_hlc_truth_identity_v1',
        'target_contract_sha256': spec['contract_sha256'],
        'arrays_sha256': _native_prior_array_sha({key: truth[key] for key in keys}),
        'target_observation_certificate_ref': certificate})['contract_sha256']


def native_future_state_loss(*, model_output, truth, fold_upper_ns, target_contract,
                             training_objective=None):
    """Partial likelihood uses known activity and only certified conditional side."""
    _native_future_state_need(training_objective is None or (type(training_objective) is str
        and training_objective == 'M5_side_mean'), 'TRAINING_OBJECTIVE')
    activity, side = _native_future_state_output(model_output)
    masks = _native_future_state_truth(truth, rows=len(activity),
        fold_upper_ns=fold_upper_ns, target_contract=target_contract)
    sums, counts = {}, {}
    for name, logits, label in (('activity', activity, 'activity'), ('side', side, 'side_up')):
        mask = torch.as_tensor(masks[name], device=logits.device)
        target = torch.as_tensor(truth[label], dtype=logits.dtype, device=logits.device)
        nll = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction='none')
        sums[name] = torch.where(mask, nll, torch.zeros_like(nll)).sum(dim=0)
        counts[name] = mask.sum(dim=0)
    total = sums['activity'].sum() + sums['side'].sum()
    count = counts['activity'].sum()
    _native_future_state_need(bool(torch.isfinite(total)), 'NONFINITE')
    if training_objective is None:
        loss = total / count.clamp(min=1)
    else:
        loss = sums['side'][0] / counts['side'][0].clamp(min=1) + (
            sums['activity'].sum() + sums['side'][1:].sum()) / count.clamp(min=1)
        _native_future_state_need(bool(torch.isfinite(loss)), 'NONFINITE')
    result = {'loss': loss, 'loss_sums': sums, 'counts': counts,
        'count': int(count), 'skip_update': not bool(count),
        'contract_sha256': native_future_state_objective_contract(
            target_contract=target_contract, training_objective=training_objective)['contract_sha256']}
    if target_contract['schema_version'] in _PROVIDER_HLC_SCHEMAS:
        result.update(truth_sha256=native_future_state_truth_sha256(truth, target_contract=target_contract),
                      target_observation_certificate_ref=dict(truth['target_observation_certificate_ref']))
    return result


def native_future_state_score_sums(*, model_output, truth, fold_upper_ns, target_contract):
    """Per-TF sums retain separate activity, certified side and singleton supports."""
    activity, side = _native_future_state_output(model_output)
    masks = _native_future_state_truth(truth, rows=len(activity),
        fold_upper_ns=fold_upper_ns, target_contract=target_contract)
    raw = {'activity': activity.detach().cpu().numpy().astype(np.float64),
           'side': side.detach().cpu().numpy().astype(np.float64)}
    logp = {name: -np.logaddexp(0.0, -value) for name, value in raw.items()}
    logq = {name: -np.logaddexp(0.0, value) for name, value in raw.items()}
    probs = {name: np.exp(value) for name, value in logp.items()}
    class_logp = np.stack((logp['activity'] + logq['side'], logq['activity'],
                           logp['activity'] + logp['side']), axis=-1)
    class_probs = np.exp(class_logp)
    report = {}
    for j, tf in enumerate(TIMEFRAMES):
        cells = {}
        partial_sum = 0.0
        for name, label in (('activity', 'activity'), ('side', 'side_up')):
            mask = masks[name][:, j]
            y = truth[label][mask, j]
            nll = -np.where(y, logp[name][mask, j], logq[name][mask, j])
            partial_sum += float(nll.sum())
            cells[name] = {'count': int(mask.sum()),
                'unique_target_starts': int(np.unique(truth['target_start_ns'][mask, j]).size),
                'brier_sum': float(np.square(probs[name][mask, j] - y).sum()),
                'log_loss_sum': float(nll.sum())}
        mask = masks['singleton'][:, j]
        labels = np.where(~truth['activity'][mask, j], 1,
                          np.where(truth['side_up'][mask, j], 2, 0))
        selected = class_probs[mask, j]
        cells['three_class'] = {'count': int(mask.sum()),
            'unique_target_starts': int(np.unique(truth['target_start_ns'][mask, j]).size),
            'brier_sum': float(np.square(selected - np.eye(3)[labels]).sum()),
            'log_loss_sum': float(-class_logp[mask, j][np.arange(len(labels)), labels].sum())}
        cells['partial_log_loss_sum'] = partial_sum
        report[tf] = cells
    result = {'schema_version': 'gx1_native_m5_fully_future_state_score_sums_v1',
        'contract_sha256': native_future_state_objective_contract(
            target_contract=target_contract)['contract_sha256'],
        'class_order': ['DOWN', 'FLAT', 'UP'], 'per_tf': report}
    if target_contract['schema_version'] in _PROVIDER_HLC_SCHEMAS:
        result.update(truth_sha256=native_future_state_truth_sha256(truth, target_contract=target_contract),
                      target_observation_certificate_ref=dict(truth['target_observation_certificate_ref']))
    return result


def native_future_state_train_prior_contract(*, target_contract):
    spec = _native_future_state_spec(target_contract)
    return _native_prior_seal({
        'schema_version': 'gx1_native_m5_fully_future_state_train_prior_contract_v1',
        'target_contract_sha256': spec['contract_sha256'],
        'objective_contract_sha256': native_future_state_objective_contract(
            target_contract=target_contract)['contract_sha256'],
        'timeframes': list(TIMEFRAMES), 'binary_class_order': [False, True],
        'pseudocount_per_class': 1,
        'formula': '(TRAIN_binary_class_count+1)/(TRAIN_binary_count+2)',
        'activity_fit_mask': 'activity_known', 'side_fit_mask': 'side_known',
        'zero_support': 'UNFITTED_uniform_pseudocount_reference',
        'control_selection_or_refit': False,
    })


def require_native_future_state_train_prior(value, *, target_contract):
    from gx1.contracts.entry_model_native_input_normalization_v1 import NATIVE_M5_TRAIN_FIT_CUTOFF_NS
    need = _native_future_state_need
    spec = native_future_state_train_prior_contract(target_contract=target_contract)
    need(type(value) is dict and set(value) == {'schema_version', 'prior_contract_sha256',
        'target_contract_sha256', 'objective_contract_sha256', 'timeframes',
        'fit_population', 'per_task', 'contract_sha256'} and value['schema_version'] ==
        'gx1_native_m5_fully_future_state_train_prior_v1', 'PRIOR_SCHEMA')
    need(all(value[key] == spec[key] for key in ('target_contract_sha256',
        'objective_contract_sha256', 'timeframes'))
        and value['prior_contract_sha256'] == spec['contract_sha256'], 'PRIOR_IDENTITY')
    population = value['fit_population']
    need(type(population) is dict and set(population) == {'scope', 'cutoff_ns', 'issue_rows',
        'first_issue_ns', 'last_issue_ns', 'issue_ns_sha256', 'truth_sha256'}
        and population['scope'] == 'TRAIN', 'PRIOR_POPULATION')
    need(type(population['cutoff_ns']) is int
        and 0 < population['cutoff_ns'] <= NATIVE_M5_TRAIN_FIT_CUTOFF_NS
        and population['cutoff_ns'] % 300_000_000_000 == 0
        and type(population['issue_rows']) is int and population['issue_rows'] > 0
        and type(population['first_issue_ns']) is int and type(population['last_issue_ns']) is int
        and 0 < population['first_issue_ns'] <= population['last_issue_ns'] < population['cutoff_ns']
        and population['first_issue_ns'] % 300_000_000_000 == 0
        and population['last_issue_ns'] % 300_000_000_000 == 0, 'PRIOR_TRAIN_CUTOFF')
    need(type(value['per_task']) is dict and set(value['per_task']) == {'activity', 'side'}, 'PRIOR_TASKS')
    hashes = [population['issue_ns_sha256'], population['truth_sha256']]
    for task, cells in value['per_task'].items():
        need(type(cells) is dict and set(cells) == set(TIMEFRAMES), 'PRIOR_TIMEFRAMES')
        for tf, cell in cells.items():
            need(type(cell) is dict and set(cell) == {'class_counts', 'count', 'unique_target_starts',
                'mask_sha256', 'population_sha256', 'probabilities', 'fit_status'}, 'PRIOR_CELL_SCHEMA')
            counts, count, unique = cell['class_counts'], cell['count'], cell['unique_target_starts']
            need(type(counts) is list and len(counts) == 2
                and all(type(n) is int and n >= 0 for n in counts)
                and type(count) is int and count == sum(counts) and count <= population['issue_rows']
                and type(unique) is int and 0 <= unique <= count and (unique > 0) == (count > 0)
                and cell['fit_status'] == ('FITTED' if count else 'UNFITTED'), 'PRIOR_COUNTS')
            probabilities = cell['probabilities']
            need(type(probabilities) is list and len(probabilities) == 2
                and all(type(p) is float and np.isfinite(p) and 0 < p < 1 for p in probabilities)
                and probabilities == [(n + 1) / (count + 2) for n in counts], 'PRIOR_LAPLACE_ONE')
            hashes += [cell['mask_sha256'], cell['population_sha256']]
    for tf in TIMEFRAMES:
        need(value['per_task']['side'][tf]['count'] <=
             value['per_task']['activity'][tf]['class_counts'][1], 'PRIOR_SIDE_SUPPORT')
    need(all(isinstance(h, str) and len(h) == 64 and all(c in '0123456789abcdef' for c in h)
             for h in hashes), 'PRIOR_HASH_FIELDS')
    need(value == _native_prior_seal({k: v for k, v in value.items() if k != 'contract_sha256'}), 'PRIOR_HASH')
    return json.loads(json.dumps(value))


def fit_native_future_state_train_prior(*, truth, fold_upper_ns, target_contract):
    """Separate frozen TRAIN-only Laplace-one binary reference probabilities."""
    from gx1.contracts.entry_model_native_input_normalization_v1 import NATIVE_M5_TRAIN_FIT_CUTOFF_NS
    need = _native_future_state_need
    need(type(truth) is dict and isinstance(truth.get('issue_ns'), np.ndarray)
        and truth['issue_ns'].ndim == 1 and len(truth['issue_ns']) > 0
        and type(fold_upper_ns) is int
        and 0 < fold_upper_ns <= NATIVE_M5_TRAIN_FIT_CUTOFF_NS, 'PRIOR_TRAIN_CUTOFF')
    issues = truth['issue_ns']
    need(np.all(np.diff(issues) > 0), 'PRIOR_ISSUE_ORDER')
    masks = _native_future_state_truth(truth, rows=len(issues), fold_upper_ns=fold_upper_ns,
        target_contract=target_contract)
    per_task = {}
    for task, label in (('activity', 'activity'), ('side', 'side_up')):
        cells = {}
        for j, tf in enumerate(TIMEFRAMES):
            mask = masks[task][:, j]
            labels = truth[label][mask, j]
            starts = truth['target_start_ns'][mask, j]
            counts = np.bincount(labels.astype(np.int64), minlength=2).tolist()
            count = int(mask.sum())
            cells[tf] = {'class_counts': counts, 'count': count,
                'unique_target_starts': int(np.unique(starts).size),
                'mask_sha256': hashlib.sha256(np.ascontiguousarray(mask).tobytes()).hexdigest(),
                'population_sha256': _native_prior_array_sha({'issue_ns': issues[mask],
                    'target_start_ns': starts, 'label': labels}),
                'probabilities': [(n + 1) / (count + 2) for n in counts],
                'fit_status': 'FITTED' if count else 'UNFITTED'}
        per_task[task] = cells
    spec = native_future_state_train_prior_contract(target_contract=target_contract)
    keys = ('issue_ns', 'target_start_ns', 'validity_ns', 'target_present', 'mature',
            'nominal_complete', 'state_window_complete', 'partial_range_active',
            'activity_known', 'activity', 'side_known', 'side_up')
    prior = _native_prior_seal({
        'schema_version': 'gx1_native_m5_fully_future_state_train_prior_v1',
        'prior_contract_sha256': spec['contract_sha256'],
        **{key: spec[key] for key in ('target_contract_sha256', 'objective_contract_sha256', 'timeframes')},
        'fit_population': {'scope': 'TRAIN', 'cutoff_ns': fold_upper_ns, 'issue_rows': len(issues),
            'first_issue_ns': int(issues[0]), 'last_issue_ns': int(issues[-1]),
            'issue_ns_sha256': hashlib.sha256(np.ascontiguousarray(issues).tobytes()).hexdigest(),
            'truth_sha256': native_future_state_truth_sha256(truth, target_contract=target_contract)},
        'per_task': per_task})
    return require_native_future_state_train_prior(prior, target_contract=target_contract)


def native_future_state_train_prior_logits(prior, *, rows, target_contract):
    """Frozen constant primitive logits; output only, never model input."""
    prior = require_native_future_state_train_prior(prior, target_contract=target_contract)
    _native_future_state_need(type(rows) is int and rows > 0, 'PRIOR_SCORE_ROWS')
    result = {}
    for task, key in (('activity', 'activity_logits'), ('side', 'side_logits')):
        probabilities = np.asarray([prior['per_task'][task][tf]['probabilities']
                                    for tf in TIMEFRAMES], np.float64)
        logits = np.log(probabilities[:, 1]) - np.log(probabilities[:, 0])
        result[key] = torch.from_numpy(np.broadcast_to(logits.astype(np.float32),
            (rows, len(TIMEFRAMES))).copy())
    return result


def _all_tf_provider_hlc_state_masks(truth, *, shape):
    from gx1.contracts.native_future_state_provider_hlc_v1 import require_all_tf_provider_hlc_certificate_ref
    need = _native_future_state_need
    require_all_tf_provider_hlc_certificate_ref(truth.get('target_observation_certificate_ref'))
    for name in ('provider_hlc_observed', 'state_hlc_observed'):
        value = truth.get(name)
        need(isinstance(value, np.ndarray) and value.dtype == np.bool_ and value.shape == shape, 'MASK_' + name)
    provider, observed = truth['provider_hlc_observed'], truth['state_hlc_observed']
    mature, complete, partial = truth['mature'], truth['state_window_complete'], truth['partial_range_active']
    known, active, side, up = truth['activity_known'], truth['activity'], truth['side_known'], truth['side_up']
    need(not np.any(provider[:, 0]) and np.array_equal(provider[:, 1:], mature[:, 1:])
         and np.array_equal(complete[:, 0], mature[:, 0])
         and np.array_equal(observed, complete | provider), 'ALL_TF_PROVIDER_HLC_OBSERVABILITY')
    need(not np.any(complete & ~mature)
         and not np.any((truth['nominal_complete'] & mature) & ~complete)
         and not np.any(known & ~(mature & (observed | partial)))
         and not np.any(partial & ~(mature & known & active & ~complete))
         and not np.any(active & ~known)
         and not np.any(side & ~(known & active & observed))
         and not np.any(up & ~side), 'STATE_MASKS')
    return {'activity': known, 'side': side, 'singleton': (known & ~active) | side}



# Opt-in joint50 objective; existing state and paired objectives are unchanged.
_JOINT_STATE_PATH_OUTPUTS = {'activity_logits', 'certifiability_logits', 'side_logits',
                           'joint_path_mean_atr', 'joint_path_prediction_valid'}
_JOINT_GEOMETRY_CLASSES = ('FLAT', 'ACTIVE_AMBIG', 'CERT_DOWN', 'CERT_UP')


def joint_state_path_objective_contract(*, observation_contracts):
    from gx1.contracts import native_m5_low_adverse_targets_v1 as joint
    need = _native_future_state_need
    need(type(observation_contracts) is dict and set(observation_contracts) == {'TRAIN', 'DEV'}, 'JOINT_OBSERVATION_ROLES')
    train, dev = (_native_future_state_spec(observation_contracts[k]) for k in ('TRAIN', 'DEV'))
    need(train['contract_sha256'] == joint.JOINT_STATE_SHA and dev['contract_sha256'] == joint.JOINT_DEV_STATE_SHA,
         'JOINT_TRAIN_V3_DEV_V1_NO_PROVIDER_ALIAS')
    return _native_prior_seal({'schema_version': joint.JOINT_SCHEMA + '_objective',
        'model_function': joint.JOINT_MODEL_FUNCTION,
        'observation_contract_sha256': {'TRAIN': train['contract_sha256'], 'DEV': dev['contract_sha256']},
        'class_order': list(_JOINT_GEOMETRY_CLASSES),
        'factorization': ['1-a', 'a*(1-c)', 'a*c*(1-u)', 'a*c*u'],
        'side_meaning': 'UP_given_ACTIVE_and_certificate_not_unconditional_market_UP',
        'state_numerator': 'F64_known_A_BCE_plus_known_C_BCE_plus_certified_S_BCE',
        'C_mask': 'known_ACTIVE_and_observed_HLC_partial_ACTIVE_without_HLC_is_UNKNOWN',
        'continuous_numerator': 'F64_sum_known_squared_residual_over_frozen_TRAIN_RMS_squared',
        'TRAIN_M': 'all_TRAIN_known_A_plus_all35continuous_known_no_C_or_S_pseudoobservations',
        'batch_loss': '(TRAIN_rows/96)*batch_numerator/frozen_TRAIN_M_including_tail',
        'score_denominator': 'own_cohort_known_A_plus_35continuous_known',
        'unsupported_outputs': 'graph_connected_zero_direct_gradient',
        'all_null_batch': 'consume_cursor_skip_optimizer_scheduler_EMA',
        'class_horizon_utility_or_task_weights': False, 'training_admitted': False})


def _joint_state_path_output(model_output, *, allow_f64=False):
    need = _native_future_state_need
    need(type(model_output) is dict and set(model_output) == _JOINT_STATE_PATH_OUTPUTS, 'JOINT_OUTPUT_KEYS')
    values = [model_output[k] for k in ('activity_logits', 'certifiability_logits', 'side_logits', 'joint_path_mean_atr')]
    first = values[0]; allowed = (torch.float32, torch.float64) if allow_f64 else (torch.float32,)
    need(isinstance(first, torch.Tensor) and first.ndim == 2 and first.shape[0] > 0 and first.shape[1] == 5,
         'JOINT_OUTPUT_ROWS')
    n = len(first)
    for i, value in enumerate(values):
        need(isinstance(value, torch.Tensor) and value.dtype in allowed and value.device == first.device
             and value.shape == ((n, 5, 7) if i == 3 else (n, 5)), 'JOINT_OUTPUT_STORAGE')
    valid = model_output['joint_path_prediction_valid']
    need(isinstance(valid, torch.Tensor) and valid.dtype == torch.bool and valid.shape == (n, 5, 7)
         and valid.device == first.device and bool(valid.all()), 'JOINT_NO_NUMERICAL_VALIDITY_TARGET_FILTER')
    return values


def _joint_state_path_masks(truth, *, rows, fold_upper_ns, observation_contracts, observation_role):
    joint_state_path_objective_contract(observation_contracts=observation_contracts)
    _native_future_state_need(observation_role in ('TRAIN', 'DEV'), 'JOINT_OBSERVATION_ROLE')
    spec = observation_contracts[observation_role]
    canonical = _native_future_state_truth(truth, rows=rows, fold_upper_ns=fold_upper_ns, target_contract=spec)
    observed = truth['state_hlc_observed'] if observation_role == 'TRAIN' else truth['state_window_complete']
    masks = {'A': canonical['activity'],
             'C': canonical['activity'] & truth['activity'] & observed,
             'S': canonical['side']}
    _native_future_state_need(np.all(~masks['S'] | masks['C']), 'JOINT_CERTIFIED_SIDE_SUBSET')
    return masks


def _joint_path_loss_inputs(prediction, target, known, rms):
    need = _native_future_state_need
    need(isinstance(target, torch.Tensor) and target.dtype == torch.float64
         and isinstance(known, torch.Tensor) and known.dtype == torch.bool
         and prediction.shape == target.shape == known.shape
         and prediction.device == target.device == known.device == rms.device
         and bool((known[:, :, 1:] == known[:, :, 1:2]).all()), 'JOINT_CONTINUOUS_AXES_COMMON_PATH_MASK')
    for lo, hi in ((2, 3), (5, 6)):
        mask = known[:, :, lo]
        need(bool((target[:, :, lo][mask] >= 0).all()) and bool((target[:, :, hi][mask] >= target[:, :, lo][mask]).all())
             and bool((prediction[:, :, lo][mask] >= 0).all())
             and bool((prediction[:, :, hi][mask] >= prediction[:, :, lo][mask]).all()), 'JOINT_CONTINUOUS_MAE_ORDER')
    truth, predicted = target[known], prediction[known].to(torch.float64)
    need(bool(torch.isfinite(truth).all()) and bool(torch.isfinite(predicted).all()), 'JOINT_CONTINUOUS_KNOWN_FINITE')
    residual = torch.zeros_like(target).masked_scatter(known, predicted - truth)
    return residual.square().sum(dim=0), (residual / rms).square().sum(dim=0), known.sum(dim=0)


def joint_state_path_loss(*, model_output, truth, target_atr, target_known, fold_upper_ns,
                          observation_contracts, fit_rms_atr, train_known_counts,
                          train_state_known_counts, train_M, fit_rows, nominal_batch_rows=96):
    """One frozen global denominator; UNKNOWN is indexed out before arithmetic."""
    a, c, s, means = _joint_state_path_output(model_output)
    need = _native_future_state_need; n = len(a); device = a.device
    need(type(fit_rows) is int and fit_rows > 0 and type(nominal_batch_rows) is int
         and nominal_batch_rows == 96 and n <= nominal_batch_rows and type(train_M) is int and train_M > 0,
         'JOINT_FIXED_BATCH_AND_M')
    for value, dtype, shape, name in (
            (fit_rms_atr, torch.float64, (5, 7), 'RMS'),
            (train_known_counts, torch.int64, (5, 7), 'CONTINUOUS_COUNTS'),
            (train_state_known_counts, torch.int64, (3, 5), 'STATE_COUNTS')):
        need(isinstance(value, torch.Tensor) and value.dtype == dtype and value.shape == shape
             and value.device == device and not value.requires_grad and bool(torch.isfinite(value).all())
             and bool((value > 0).all()), 'JOINT_FIXED_' + name)
    need(bool((train_known_counts <= fit_rows).all()) and bool((train_state_known_counts <= fit_rows).all())
         and train_M == int(train_state_known_counts[0].sum()) + int(train_known_counts.sum()),
         'JOINT_GLOBAL_M_WITHOUT_C_S_PSEUDOCOUNTS')
    masks = _joint_state_path_masks(truth, rows=n, fold_upper_ns=fold_upper_ns,
        observation_contracts=observation_contracts, observation_role='TRAIN')
    # Empty slices keep every output connected without evaluating UNKNOWN NaNs.
    zero = sum(value.reshape(-1)[:0].sum().to(torch.float64) for value in (a, c, s, means))
    sums, counts = {}, {}
    for index, (key, logits, label) in enumerate((('A', a, 'activity'), ('C', c, 'side_known'), ('S', s, 'side_up'))):
        mask = torch.as_tensor(masks[key], device=device)
        y = torch.as_tensor(truth[label], device=device)
        cells = []
        for j in range(5):
            z = logits[:, j][mask[:, j]].to(torch.float64)
            labels = y[:, j][mask[:, j]].to(torch.float64)
            need(bool(torch.isfinite(z).all()), 'JOINT_STATE_KNOWN_FINITE')
            cells.append(torch.nn.functional.binary_cross_entropy_with_logits(z, labels, reduction='sum'))
        sums[key] = torch.stack(cells); counts[key] = mask.sum(dim=0)
        need(bool((counts[key] <= train_state_known_counts[index]).all()), 'JOINT_BATCH_EXCEEDS_STATE_SUPPORT')
    raw_sse, normalized_sse, continuous_counts = _joint_path_loss_inputs(means, target_atr, target_known, fit_rms_atr)
    need(bool((continuous_counts <= train_known_counts).all()), 'JOINT_BATCH_EXCEEDS_CONTINUOUS_SUPPORT')
    state_sum = sum(value.sum() for value in sums.values())
    numerator = state_sum + normalized_sse.sum() + zero
    observed = int(counts['A'].sum()) + int(continuous_counts.sum())
    need(bool(torch.isfinite(numerator)), 'JOINT_FINITE_NUMERATOR')
    scaled = (fit_rows / nominal_batch_rows) * numerator / train_M
    return {'loss': scaled if observed else None, 'zero_loss_anchor': zero,
        'numerator': numerator, 'state_loss_sums': sums, 'state_known_counts': counts,
        'raw_squared_sums': raw_sse, 'normalized_squared_sums': normalized_sse,
        'continuous_known_counts': continuous_counts, 'observed_denominator': observed,
        'frozen_TRAIN_M': train_M, 'all_null_batch': not bool(observed),
        'skip_update': not bool(observed), 'optimizer_step_allowed': bool(observed)}


def joint_state_path_log_probabilities(*, model_output, observation_contracts, observation_role):
    """Four observed geometry outcomes; AMBIG is not an imputed market class."""
    joint_state_path_objective_contract(observation_contracts=observation_contracts)
    _native_future_state_need(observation_role in ('TRAIN', 'DEV'), 'JOINT_OBSERVATION_ROLE')
    a, c, s, _ = _joint_state_path_output(model_output, allow_f64=True)
    _native_future_state_need(all(bool(torch.isfinite(v).all()) for v in (a, c, s)), 'JOINT_FINITE_STATE_LOGITS')
    a, c, s = (v.to(torch.float64) for v in (a, c, s)); f = torch.nn.functional.logsigmoid
    result = torch.stack((f(-a), f(a) + f(-c), f(a) + f(c) + f(-s), f(a) + f(c) + f(s)), dim=-1)
    _native_future_state_need(bool(torch.isfinite(result).all()), 'JOINT_FINITE_GEOMETRY_LOG_PROBABILITIES')
    return result


def joint_state_path_score_sums(*, model_output, truth, target_atr, target_known,
                                fold_upper_ns, observation_contracts, observation_role,
                                fit_rms_atr, train_prior_probability):
    """Own-cohort sums/counts; frozen TRAIN units, no score-time fitting."""
    from gx1.audit.native_future_state_accuracy_bias_metrics_v1 import binary_summary
    from gx1.contracts.native_m5_low_adverse_targets_v1 import JOINT_COORDINATE_NAMES, JOINT_HORIZONS
    a, c, s, means = _joint_state_path_output(model_output, allow_f64=True)
    need = _native_future_state_need; n = len(a)
    masks = _joint_state_path_masks(truth, rows=n, fold_upper_ns=fold_upper_ns,
        observation_contracts=observation_contracts, observation_role=observation_role)
    logp = joint_state_path_log_probabilities(model_output=model_output,
        observation_contracts=observation_contracts, observation_role=observation_role)
    need(isinstance(target_atr, np.ndarray) and target_atr.dtype == np.float64
         and isinstance(target_known, np.ndarray) and target_known.dtype == np.bool_
         and target_atr.shape == target_known.shape == (n, 5, 7), 'JOINT_SCORE_CONTINUOUS_ARRAYS')
    rms = np.asarray(fit_rms_atr, np.float64)
    need(rms.shape == (5, 7) and np.isfinite(rms).all() and np.all(rms > 0)
         and set(train_prior_probability) == {'A', 'C', 'S'}, 'JOINT_FROZEN_SCORE_REFERENCES')
    prior = {k: np.asarray(v, np.float64) for k, v in train_prior_probability.items()}
    need(all(v.shape == (5,) and np.isfinite(v).all() and np.all((v > 0) & (v < 1)) for v in prior.values()),
         'JOINT_SUPPORTED_FROZEN_BINARY_PRIORS')
    raw = {key: value.detach().cpu().numpy().astype(np.float64)
           for key, value in (('A', a), ('C', c), ('S', s))}
    pred = means.detach().cpu().numpy().astype(np.float64)
    need(np.all(target_known[:, :, 1:] == target_known[:, :, 1:2]), 'JOINT_SCORE_COMMON_PATH_MASK')
    for lo, hi in ((2, 3), (5, 6)):
        mask = target_known[:, :, lo]
        need(np.all(target_atr[:, :, lo][mask] >= 0) and np.all(target_atr[:, :, hi][mask] >= target_atr[:, :, lo][mask])
             and np.all(pred[:, :, lo][mask] >= 0) and np.all(pred[:, :, hi][mask] >= pred[:, :, lo][mask]),
             'JOINT_SCORE_MAE_ORDER')
    need(np.isfinite(target_atr[target_known]).all() and np.isfinite(pred[target_known]).all(), 'JOINT_SCORE_KNOWN_FINITE')
    logs = logp.detach().cpu().numpy(); probs = np.exp(logs)
    per_tf = {}; total = 0.0; denominator = 0
    labels = {'A': truth['activity'], 'C': truth['side_known'], 'S': truth['side_up']}
    for j, tf in enumerate(TIMEFRAMES):
        cells = {}; state_nll = 0.0
        for key in ('A', 'C', 'S'):
            mask = masks[key][:, j]
            cells[key] = binary_summary(raw[key][mask, j], labels[key][mask, j],
                                       train_positive_prior=float(prior[key][j]))
            cells[key]['unique_target_starts'] = int(np.unique(truth['target_start_ns'][mask, j]).size)
            state_nll += cells[key]['log_loss_sum']
        geometry_mask = (masks['A'][:, j] & ~truth['activity'][:, j]) | masks['C'][:, j]
        geometry_labels = np.where(~truth['activity'][geometry_mask, j], 0,
            np.where(~truth['side_known'][geometry_mask, j], 1, np.where(truth['side_up'][geometry_mask, j], 3, 2)))
        selected = probs[geometry_mask, j]; selected_logs = logs[geometry_mask, j]; count = len(selected)
        geometry = {'count': count,
            'log_loss_sum': float(-selected_logs[np.arange(count), geometry_labels].sum()),
            'Brier_sum': float(np.square(selected - np.eye(4)[geometry_labels]).sum()),
            'log_loss_mean': float(-selected_logs[np.arange(count), geometry_labels].mean()) if count else None,
            'Brier_mean': float(np.square(selected - np.eye(4)[geometry_labels]).sum(axis=1).mean()) if count else None,
            'per_class': {}}
        pa, pc, ps = (prior[k][j] for k in ('A', 'C', 'S'))
        class_prior = (1-pa, pa*(1-pc), pa*pc*(1-ps), pa*pc*ps)
        for k, name in enumerate(_JOINT_GEOMETRY_CLASSES):
            others = torch.logsumexp(logp[:, j, [i for i in range(4) if i != k]], dim=-1)
            logits = (logp[:, j, k] - others).detach().cpu().numpy()
            geometry['per_class'][name] = binary_summary(logits[geometry_mask], geometry_labels == k,
                                                        train_positive_prior=float(class_prior[k]))
        continuous = []
        for coordinate in range(7):
            mask = target_known[:, j, coordinate]; count_known = int(mask.sum())
            delta = pred[mask, j, coordinate] - target_atr[mask, j, coordinate]
            raw_sum = float(np.square(delta).sum()); normalized = float(np.square(delta / rms[j, coordinate]).sum())
            continuous.append({'coordinate_name': JOINT_COORDINATE_NAMES[coordinate],
                'known_count': count_known, 'raw_squared_sum': raw_sum,
                'normalized_squared_sum': normalized, 'raw_MSE': raw_sum/count_known if count_known else None,
                'normalized_MSE': normalized/count_known if count_known else None})
        known_a = int(masks['A'][:, j].sum())
        total += state_nll + sum(v['normalized_squared_sum'] for v in continuous)
        denominator += known_a + sum(v['known_count'] for v in continuous)
        per_tf[tf] = {'binary': cells, 'coarsened_state_log_loss_sum': state_nll,
            'coarsened_state_known_count': known_a, 'coarsened_state_NLL': state_nll/known_a if known_a else None,
            'geometry4': geometry, 'continuous': continuous,
            'equal_mean_of_seven_normalized_MSE': float(np.mean([v['normalized_MSE'] for v in continuous]))
                if all(v['known_count'] for v in continuous) else None}
    need(np.isfinite(total) and denominator >= 0, 'JOINT_FINITE_COHORT_SUMS')
    return {'schema_version': 'gx1_native_m5_joint_state_path_score_sums_v1',
        'observation_role': observation_role, 'observation_contract_sha256': observation_contracts[observation_role]['contract_sha256'],
        'class_order': list(_JOINT_GEOMETRY_CLASSES), 'timeframes': list(TIMEFRAMES),
        'coordinate_names': list(JOINT_COORDINATE_NAMES), 'issue_horizon_minutes': list(JOINT_HORIZONS), 'per_tf': per_tf,
        'numerator': total, 'denominator': denominator, 'objective': total/denominator if denominator else None,
        'TRAIN_statistics_modified': False, 'new_labels_or_thresholds': False,
        'ambiguous_or_missing_HLC_is_FLAT': False, 'unconditional_market_direction_claimed': False}


# Additive causal dynamic-state/first-turn supervision. Legacy objectives above
# retain their identities, denominators and output APIs.
DYNAMIC_MODEL_FUNCTION = 'native_m5_dynamic_state_transition'
DYNAMIC_SCHEMA = 'gx1_native_m5_dynamic_state_transition_v1'
DYNAMIC_LOGIT_KEYS = ('dynamic_activity_logits', 'dynamic_quiet_direction_logits',
                      'dynamic_active_direction_logits', 'first_turn_logits')
DYNAMIC_CLASS_ORDER = ('quiet_DOWN', 'quiet_UP', 'active_DOWN', 'active_UP')
DYNAMIC_PRIOR_FITTED_STATUS = 'FITTED'
DYNAMIC_PRIOR_UNFITTED_STATUS = 'UNFITTED_uniform_pseudocount_reference'
DYNAMIC_PRIOR_ZERO_SUPPORT_POLICY = 'only_empty_quiet_direction_uniform_pseudocount_reference_no_fitted_prior'
_DYNAMIC_ARRAY_DTYPES = {
    'issue_ns': '<i8', 'source_rows': '<i8', 'endpoint_ns': '<i8',
    'state_activity': '|b1', 'state_activity_known': '|b1',
    'state_direction': '|i1', 'state_direction_known': '|b1',
    'first_turn': '|b1', 'first_turn_known': '|b1', 'first_turn_ns': '<i8',
    'first_turn_id': '|S64', 'first_turn_risk_end_ns': '<i8',
    'first_turn_censor_reason': '|u1', 'endpoint_observed': '|b1',
    'reversal_count': '<i8', 'reversal_count_known': '|b1', 'target_segment_id': '<i8',
    'current_activity': '|b1', 'current_activity_known': '|b1',
    'current_direction': '|i1', 'current_direction_known': '|b1', 'current_segment_id': '<i8',
    'current_available_ns': '<i8', 'current_atr_available_ns': '<i8', 'current_anchor_atr_available_ns': '<i8'}


def _dynamic_target_contract():
    from gx1.contracts.market_state_native_m5_targets_v1 import dynamic_transition_contract
    return dynamic_transition_contract()


def _dynamic_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _dynamic_array_headers(truth):
    return {k: {'shape': list(truth[k].shape), 'dtype': truth[k].dtype.str,
        'sha256': hashlib.sha256(np.ascontiguousarray(truth[k]).tobytes()).hexdigest()}
        for k in _DYNAMIC_ARRAY_DTYPES}


def dynamic_transition_task_contract(*, base_task_contract, base_target_certificate,
                                     base_fit_statistics, source_refs, array_headers, lower_ns):
    """Bind a previously published dynamic certificate; no IO or fitting occurs.

    The certificate precedes this task and binds source/arrays/population, never
    this task or its future statistics. This makes the reference graph acyclic.
    """
    from gx1.contracts import native_m5_low_adverse_targets_v1 as base
    task, cert, stats = base.require_joint_model_data(base_task_contract,
        base_target_certificate, base_fit_statistics)
    _native_future_state_need(lower_ns == task['lower_ns'], 'DYNAMIC_EXACT_BASE_LOWER')
    value = _native_prior_seal({'schema_version': DYNAMIC_SCHEMA + '_task',
        'model_function': DYNAMIC_MODEL_FUNCTION, 'target_contract': _dynamic_target_contract(),
        'base_joint_task_contract_sha256': task['contract_sha256'],
        'base_joint_target_certificate_sha256': cert['contract_sha256'],
        'base_joint_fit_statistics_sha256': stats['contract_sha256'],
        'source_refs': source_refs, 'array_headers': array_headers, 'rows': task['rows'],
        'lower_ns': lower_ns, 'fit_cutoff_ns': task['fit_cutoff_ns'],
        'issue_ns_sha256': task['issue_ns_sha256'], 'source_rows_sha256': task['source_rows_sha256'],
        'timeframes': list(TIMEFRAMES), 'nominal_batch_rows': 96, 'training_admitted': False})
    return require_dynamic_transition_task(value)


def require_dynamic_transition_task(value):
    """Exact semantic, population and materialized-header identity, metadata only."""
    from gx1.contracts import native_m5_low_adverse_targets_v1 as base
    need = _native_future_state_need
    keys = {'schema_version', 'model_function', 'target_contract',
        'base_joint_task_contract_sha256', 'base_joint_target_certificate_sha256',
        'base_joint_fit_statistics_sha256', 'source_refs', 'array_headers', 'rows',
        'lower_ns', 'fit_cutoff_ns', 'issue_ns_sha256', 'source_rows_sha256', 'timeframes',
        'nominal_batch_rows', 'training_admitted', 'contract_sha256'}
    need(type(value) is dict and set(value) == keys
        and value['contract_sha256'] == _dynamic_sha({k: v for k, v in value.items() if k != 'contract_sha256'}),
        'DYNAMIC_TASK_SEAL')
    need(value['schema_version'] == DYNAMIC_SCHEMA + '_task'
        and value['model_function'] == DYNAMIC_MODEL_FUNCTION
        and value['target_contract'] == _dynamic_target_contract()
        and value['timeframes'] == list(TIMEFRAMES)
        and type(value['nominal_batch_rows']) is int and value['nominal_batch_rows'] == 96
        and value['training_admitted'] is False, 'DYNAMIC_TASK_IDENTITY')
    n, lo, hi = (value[k] for k in ('rows', 'lower_ns', 'fit_cutoff_ns'))
    tick = 300_000_000_000
    need(type(n) is int and n > 0 and type(lo) is int and type(hi) is int
        and 0 < lo < hi <= int(np.datetime64('2026-01-01', 'ns').astype(np.int64))
        and lo % tick == hi % tick == 0, 'DYNAMIC_TASK_TRAIN_POPULATION')
    for key in ('issue_ns_sha256', 'source_rows_sha256', 'base_joint_task_contract_sha256',
                'base_joint_target_certificate_sha256', 'base_joint_fit_statistics_sha256'):
        need(base._hash(value[key]), 'DYNAMIC_TASK_HASH:' + key)
    need(type(value['source_refs']) is dict and set(value['source_refs']) ==
        {'native_source', 'dynamic_target_arrays', 'dynamic_target_certificate'}, 'DYNAMIC_SOURCE_ROLES')
    for ref in value['source_refs'].values(): base._ref(ref)
    headers = value['array_headers']
    need(type(headers) is dict and set(headers) == set(_DYNAMIC_ARRAY_DTYPES), 'DYNAMIC_HEADER_KEYS')
    for key, dtype in _DYNAMIC_ARRAY_DTYPES.items():
        h = headers[key]; shape = [n] if key in ('issue_ns', 'source_rows') else [n, 5]
        need(type(h) is dict and set(h) == {'shape', 'dtype', 'sha256'}
            and h['shape'] == shape and h['dtype'] == dtype and base._hash(h['sha256']),
            'DYNAMIC_HEADER:' + key)
    need(headers['issue_ns']['sha256'] == value['issue_ns_sha256']
        and headers['source_rows']['sha256'] == value['source_rows_sha256'], 'DYNAMIC_TASK_AXES')
    return json.loads(json.dumps(value))


def _dynamic_truth_labels(truth, rows):
    need = _native_future_state_need; shape = (rows, 5)
    for key in ('state_activity', 'state_activity_known', 'state_direction_known',
                'first_turn', 'first_turn_known'):
        a = truth.get(key)
        need(isinstance(a, np.ndarray) and a.dtype == np.bool_ and a.shape == shape,
            'DYNAMIC_TRUTH:' + key)
    d = truth.get('state_direction'); known = truth['state_direction_known']
    need(isinstance(d, np.ndarray) and d.dtype == np.int8 and d.shape == shape
        and np.isin(d[known], (-1, 1)).all() and np.all(d[~known] == 0)
        and not np.any(truth['state_activity'] & ~truth['state_activity_known'])
        and not np.any(truth['first_turn'] & ~truth['first_turn_known']), 'DYNAMIC_TRUTH_DOMAINS')
    return truth['state_activity_known'], truth['state_activity'], known, d == 1, truth['first_turn_known'], truth['first_turn']


def _dynamic_full_truth(truth, task):
    need = _native_future_state_need; n = task['rows']
    for key, dtype in _DYNAMIC_ARRAY_DTYPES.items():
        a = truth.get(key); shape = (n,) if key in ('issue_ns', 'source_rows') else (n, 5)
        need(isinstance(a, np.ndarray) and a.dtype.str == dtype and a.shape == shape,
            'DYNAMIC_MATERIALIZED_ARRAY:' + key)
    need(_dynamic_array_headers(truth) == task['array_headers'], 'DYNAMIC_MATERIALIZED_HEADERS')
    issues, rows, endpoint = (truth[k] for k in ('issue_ns', 'source_rows', 'endpoint_ns'))
    need(np.all(np.diff(issues) > 0) and np.all(np.diff(rows) > 0) and np.all(rows >= 0)
        and np.all(issues >= task['lower_ns']) and np.all(issues < task['fit_cutoff_ns'])
        and np.all(issues % 300_000_000_000 == 0)
        and np.array_equal(endpoint, issues[:, None] + np.asarray([5, 15, 60, 240, 1440], np.int64)[None] * 60_000_000_000),
        'DYNAMIC_MATERIALIZED_AXIS_AND_HORIZONS')
    labels = _dynamic_truth_labels(truth, n)
    a_known, _, d_known, _, t_known, turn = labels
    need(not np.any((a_known | d_known) & (endpoint >= task['fit_cutoff_ns']))
        and np.all(truth['first_turn_ns'][turn] > np.broadcast_to(issues[:, None], endpoint.shape)[turn])
        and np.all(truth['first_turn_ns'][turn] <= endpoint[turn])
        and np.all(truth['first_turn_ns'][turn] < task['fit_cutoff_ns'])
        and np.all(truth['first_turn_ns'][~turn] == -1)
        and np.all(truth['first_turn_id'][turn] != b'')
        and np.all(truth['first_turn_id'][~turn] == b'')
        and not np.any(t_known & (endpoint >= task['fit_cutoff_ns'])),
        'DYNAMIC_MATERIALIZED_MATURITY_AND_EVENT')
    return labels


def dynamic_transition_fit_statistics(*, dynamic_truth, dynamic_task_contract, base_joint_fit_statistics):
    """Own TRAIN binary priors; D-only observations create no conditional labels."""
    task = require_dynamic_transition_task(dynamic_task_contract)
    _native_future_state_need(base_joint_fit_statistics['contract_sha256'] == task['base_joint_fit_statistics_sha256'],
        'DYNAMIC_BASE_STATISTICS')
    ak, a, dk, up, tk, turn = _dynamic_full_truth(dynamic_truth, task)
    masks = (ak, ak & ~a & dk, ak & a & dk, tk)
    labels = (a, up, up, turn); counts = {}; probabilities = {}; logits = {}; fit_status = {}
    for key, mask, label in zip(DYNAMIC_LOGIT_KEYS, masks, labels):
        cells = [[int((mask[:, j] & ~label[:, j]).sum()), int((mask[:, j] & label[:, j]).sum())] for j in range(5)]
        _native_future_state_need(all(sum(cell) > 0 or key == 'dynamic_quiet_direction_logits' for cell in cells),
            'DYNAMIC_SUPPORTED_PRIOR:' + key)
        fit_status[key] = [DYNAMIC_PRIOR_FITTED_STATUS if sum(cell) else DYNAMIC_PRIOR_UNFITTED_STATUS for cell in cells]
        p = [(cell[1] + 1) / (sum(cell) + 2) for cell in cells]
        z = (np.log(np.asarray(p)) - np.log1p(-np.asarray(p))).astype(np.float32)
        counts[key] = cells; probabilities[key] = p; logits[key] = z.astype(np.float64).tolist()
    state_counts = (ak | dk).sum(axis=0, dtype=np.int64).tolist()
    turn_counts = tk.sum(axis=0, dtype=np.int64).tolist()
    base_m = base_joint_fit_statistics['global_TRAIN_M']
    value = _native_prior_seal({'schema_version': DYNAMIC_SCHEMA + '_FIT_statistics',
        'dynamic_task_contract_sha256': task['contract_sha256'],
        'base_joint_fit_statistics_sha256': task['base_joint_fit_statistics_sha256'],
        **{k: task[k] for k in ('rows', 'fit_cutoff_ns', 'issue_ns_sha256', 'source_rows_sha256')},
        'prior_class_counts': counts, 'prior_fit_status': fit_status,
        'zero_support_policy': DYNAMIC_PRIOR_ZERO_SUPPORT_POLICY, 'prior_probability_float64': probabilities,
        'factory_logits_float32': logits, 'state_union_known_counts': state_counts,
        'first_turn_known_counts': turn_counts, 'base_joint_TRAIN_M': base_m,
        'global_TRAIN_M': base_m + sum(state_counts) + sum(turn_counts),
        'conditional_direction_prior_support': 'both_activity_and_direction_known_in_own_stratum_only',
        'prior_style': 'canonical_Laplace_one_positive_plus1_total_plus2_no_label_pseudocounts',
        'input_normalization_refit': False, 'SCORE_statistics': False, 'TEST_rows': 0,
        'target_statistics_fits': 1, 'model_constructions': 0, 'training_admitted': False})
    return require_dynamic_transition_statistics(value, dynamic_task_contract=task,
        base_joint_fit_statistics=base_joint_fit_statistics)


def require_dynamic_transition_statistics(value, *, dynamic_task_contract, base_joint_fit_statistics):
    task = require_dynamic_transition_task(dynamic_task_contract); need = _native_future_state_need
    keys = {'schema_version', 'dynamic_task_contract_sha256', 'base_joint_fit_statistics_sha256',
        'rows', 'fit_cutoff_ns', 'issue_ns_sha256', 'source_rows_sha256', 'prior_class_counts',
        'prior_fit_status', 'zero_support_policy', 'prior_probability_float64', 'factory_logits_float32', 'state_union_known_counts',
        'first_turn_known_counts', 'base_joint_TRAIN_M', 'global_TRAIN_M',
        'conditional_direction_prior_support', 'prior_style', 'input_normalization_refit',
        'SCORE_statistics', 'TEST_rows', 'target_statistics_fits', 'model_constructions',
        'training_admitted', 'contract_sha256'}
    need(type(value) is dict and set(value) == keys
        and value['contract_sha256'] == _dynamic_sha({k: v for k, v in value.items() if k != 'contract_sha256'}), 'DYNAMIC_STATISTICS_SEAL')
    need(value['schema_version'] == DYNAMIC_SCHEMA + '_FIT_statistics'
        and value['dynamic_task_contract_sha256'] == task['contract_sha256']
        and value['base_joint_fit_statistics_sha256'] == task['base_joint_fit_statistics_sha256'] == base_joint_fit_statistics['contract_sha256']
        and all(value[k] == task[k] for k in ('rows', 'fit_cutoff_ns', 'issue_ns_sha256', 'source_rows_sha256')),
        'DYNAMIC_STATISTICS_IDENTITY')
    n = task['rows']
    for field in ('prior_class_counts', 'prior_probability_float64', 'factory_logits_float32', 'prior_fit_status'):
        need(type(value[field]) is dict and set(value[field]) == set(DYNAMIC_LOGIT_KEYS), 'DYNAMIC_PRIOR_KEYS')
    for key in DYNAMIC_LOGIT_KEYS:
        cells = value['prior_class_counts'][key]
        need(type(cells) is list and len(cells) == 5 and all(type(cell) is list and len(cell) == 2
            and all(type(v) is int and v >= 0 for v in cell) and 0 <= sum(cell) <= n
            and (sum(cell) > 0 or key == 'dynamic_quiet_direction_logits') for cell in cells), 'DYNAMIC_PRIOR_COUNTS')
        expected_status = [DYNAMIC_PRIOR_FITTED_STATUS if sum(cell) else DYNAMIC_PRIOR_UNFITTED_STATUS for cell in cells]
        need(value['prior_fit_status'][key] == expected_status, 'DYNAMIC_PRIOR_SUPPORT_STATUS')
        p = [(cell[1] + 1) / (sum(cell) + 2) for cell in cells]
        z = (np.log(np.asarray(p)) - np.log1p(-np.asarray(p))).astype(np.float32).astype(np.float64).tolist()
        need(value['prior_probability_float64'][key] == p and value['factory_logits_float32'][key] == z,
            'DYNAMIC_PRIOR_FACTORY_EXACT')
    for key in ('state_union_known_counts', 'first_turn_known_counts'):
        need(type(value[key]) is list and len(value[key]) == 5
            and all(type(v) is int and 0 <= v <= n for v in value[key]), 'DYNAMIC_SUPPORT_COUNTS')
    counts = value['prior_class_counts']
    need([sum(c) for c in counts['first_turn_logits']] == value['first_turn_known_counts']
        and all(sum(counts['dynamic_activity_logits'][j]) <= value['state_union_known_counts'][j]
            and sum(counts['dynamic_quiet_direction_logits'][j]) <= counts['dynamic_activity_logits'][j][0]
            and sum(counts['dynamic_active_direction_logits'][j]) <= counts['dynamic_activity_logits'][j][1] for j in range(5)),
        'DYNAMIC_SUPPORT_SUBSETS')
    need(type(value['base_joint_TRAIN_M']) is int and value['base_joint_TRAIN_M'] == base_joint_fit_statistics['global_TRAIN_M'] > 0
        and type(value['global_TRAIN_M']) is int and value['global_TRAIN_M'] == value['base_joint_TRAIN_M']
            + sum(value['state_union_known_counts']) + sum(value['first_turn_known_counts'])
        and value['conditional_direction_prior_support'] == 'both_activity_and_direction_known_in_own_stratum_only'
        and value['prior_style'] == 'canonical_Laplace_one_positive_plus1_total_plus2_no_label_pseudocounts'
        and value['zero_support_policy'] == DYNAMIC_PRIOR_ZERO_SUPPORT_POLICY
        and value['input_normalization_refit'] is value['SCORE_statistics'] is value['training_admitted'] is False
        and type(value['TEST_rows']) is int and value['TEST_rows'] == 0
        and type(value['target_statistics_fits']) is int and value['target_statistics_fits'] == 1
        and type(value['model_constructions']) is int and value['model_constructions'] == 0, 'DYNAMIC_GLOBAL_M_AND_SCOPE')
    return json.loads(json.dumps(value))


def dynamic_transition_objective_contract(*, dynamic_task_contract, base_joint_objective_contract):
    task = require_dynamic_transition_task(dynamic_task_contract)
    return _native_prior_seal({'schema_version': DYNAMIC_SCHEMA + '_objective',
        'model_function': DYNAMIC_MODEL_FUNCTION, 'dynamic_task_contract_sha256': task['contract_sha256'],
        'base_joint_objective_contract_sha256': base_joint_objective_contract['contract_sha256'],
        'state_class_order': list(DYNAMIC_CLASS_ORDER),
        'state_factorization': ['(1-a)*(1-q)', '(1-a)*q', 'a*(1-s)', 'a*s'],
        'state_loss': 'F64_negative_logsumexp_over_exact_compatible_observed_states',
        'first_turn_loss': 'F64_proper_masked_BCE_independent_marginal_not_endpoint_transition',
        'new_M': 'base_joint_M_plus_known_state_union_once_plus_known_first_turn',
        'batch_loss': '(TRAIN_rows/96)*unaveraged_composite_numerator/new_frozen_TRAIN_M_including_tail',
        'quiet_direction_supervised': True, 'duplicate_transition_loss': False,
        'shared_path_law_or_utility_balance_claimed': False, 'future_metadata_as_model_input': False,
        'training_admitted': False})


def _dynamic_outputs(model_output):
    need = _native_future_state_need
    values = [model_output.get(k) for k in DYNAMIC_LOGIT_KEYS]
    first = values[0]
    need(isinstance(first, torch.Tensor) and first.dtype in (torch.float32, torch.float64)
        and first.ndim == 2 and first.shape[0] > 0 and first.shape[1] == 5, 'DYNAMIC_OUTPUT_ROWS')
    need(all(isinstance(v, torch.Tensor) and v.dtype == first.dtype and v.shape == first.shape
        and v.device == first.device and bool(torch.isfinite(v).all()) for v in values), 'DYNAMIC_OUTPUT_STORAGE')
    return values


def dynamic_transition_log_probabilities(*, model_output):
    a, q, s, _ = (v.to(torch.float64) for v in _dynamic_outputs(model_output))
    f = torch.nn.functional.logsigmoid
    value = torch.stack((f(-a)+f(-q), f(-a)+f(q), f(a)+f(-s), f(a)+f(s)), dim=-1)
    _native_future_state_need(bool(torch.isfinite(value).all()), 'DYNAMIC_FINITE_STATE_LOG_PROBABILITIES')
    return value


def dynamic_transition_loss_sums(*, model_output, dynamic_truth):
    """Coarsened proper state likelihood plus independently masked first event."""
    values = _dynamic_outputs(model_output); rows = len(values[0]); device = values[0].device
    ak, active, dk, up, tk, turn = (torch.as_tensor(v, device=device) for v in _dynamic_truth_labels(dynamic_truth, rows))
    logp = dynamic_transition_log_probabilities(model_output=model_output)
    zero = sum(v.reshape(-1)[:0].sum().to(torch.float64) for v in values)
    parts = []
    for j in range(5):
        both = ak[:, j] & dk[:, j]; only_a = ak[:, j] & ~dk[:, j]; only_d = dk[:, j] & ~ak[:, j]
        label = active[:, j].long()*2 + up[:, j].long()
        singleton = -logp[both, j].gather(1, label[both, None]).sum()
        activity = torch.nn.functional.binary_cross_entropy_with_logits(values[0][only_a, j].to(torch.float64),
            active[only_a, j].to(torch.float64), reduction='sum')
        compatible_down = torch.logsumexp(logp[only_d, j][:, [0, 2]], dim=-1)
        compatible_up = torch.logsumexp(logp[only_d, j][:, [1, 3]], dim=-1)
        direction = -torch.where(up[only_d, j], compatible_up, compatible_down).sum()
        parts.append(singleton + activity + direction + zero)
    state_sums = torch.stack(parts)
    turn_sums = torch.stack([torch.nn.functional.binary_cross_entropy_with_logits(values[3][tk[:, j], j].to(torch.float64),
        turn[tk[:, j], j].to(torch.float64), reduction='sum') + zero for j in range(5)])
    numerator = state_sums.sum() + turn_sums.sum()
    _native_future_state_need(bool(torch.isfinite(numerator)), 'DYNAMIC_FINITE_LOSS_SUMS')
    return {'numerator': numerator, 'state_loss_sums': state_sums, 'first_turn_loss_sums': turn_sums,
        'state_known_counts': (ak | dk).sum(dim=0), 'first_turn_known_counts': tk.sum(dim=0),
        'state_both_known_counts': (ak & dk).sum(dim=0),
        'activity_only_counts': (ak & ~dk).sum(dim=0), 'direction_only_counts': (dk & ~ak).sum(dim=0),
        'zero_loss_anchor': zero}


def dynamic_state_transition_loss(*, model_output, truth, target_atr, target_known, fold_upper_ns,
        observation_contracts, fit_rms_atr, train_known_counts, train_state_known_counts,
        train_M, fit_rows, dynamic_truth, dynamic_task_contract, dynamic_fit_statistics, nominal_batch_rows=96):
    """Combine unaveraged old50 and new state/event sums with one frozen M."""
    task = require_dynamic_transition_task(dynamic_task_contract); need = _native_future_state_need
    stats = require_dynamic_transition_statistics(dynamic_fit_statistics, dynamic_task_contract=task,
        base_joint_fit_statistics={'contract_sha256': task['base_joint_fit_statistics_sha256'],
            'global_TRAIN_M': int(train_state_known_counts[0].sum()) + int(train_known_counts.sum())})
    need(set(model_output) == _JOINT_STATE_PATH_OUTPUTS | set(DYNAMIC_LOGIT_KEYS)
        and type(train_M) is int and train_M == stats['global_TRAIN_M']
        and fit_rows == task['rows'] and fold_upper_ns == task['fit_cutoff_ns']
        and nominal_batch_rows == task['nominal_batch_rows'], 'DYNAMIC_FIXED_LOSS_IDENTITY')
    base = joint_state_path_loss(model_output={k: model_output[k] for k in _JOINT_STATE_PATH_OUTPUTS},
        truth=truth, target_atr=target_atr, target_known=target_known, fold_upper_ns=fold_upper_ns,
        observation_contracts=observation_contracts, fit_rms_atr=fit_rms_atr,
        train_known_counts=train_known_counts, train_state_known_counts=train_state_known_counts,
        train_M=stats['base_joint_TRAIN_M'], fit_rows=fit_rows, nominal_batch_rows=nominal_batch_rows)
    extra = dynamic_transition_loss_sums(model_output=model_output, dynamic_truth=dynamic_truth)
    need(bool((extra['state_known_counts'] <= torch.as_tensor(stats['state_union_known_counts'], device=target_atr.device)).all())
        and bool((extra['first_turn_known_counts'] <= torch.as_tensor(stats['first_turn_known_counts'], device=target_atr.device)).all()),
        'DYNAMIC_BATCH_SUPPORT')
    observed = base['observed_denominator'] + int(extra['state_known_counts'].sum()) + int(extra['first_turn_known_counts'].sum())
    numerator = base['numerator'] + extra['numerator']
    return {'loss': (fit_rows/nominal_batch_rows)*numerator/train_M if observed else None,
        'numerator': numerator, 'base_joint_numerator': base['numerator'], 'dynamic_numerator': extra['numerator'],
        'base_joint': base, 'dynamic': extra, 'observed_denominator': observed,
        'frozen_TRAIN_M': train_M, 'zero_loss_anchor': base['zero_loss_anchor'] + extra['zero_loss_anchor'],
        'all_null_batch': not bool(observed), 'skip_update': not bool(observed), 'optimizer_step_allowed': bool(observed)}


# Explicit full-day chronological direction candidate. Legacy 50/70 APIs above stay unchanged.
DIRECTION_PATH_SCHEMA = 'gx1_native_m5_direction_full_day_v1'
DIRECTION_PATH_MODEL_FUNCTION = 'native_m5_direction_full_day'
from gx1.contracts.market_state_native_m5_targets_v1 import (
    DIRECTION_PATH_STATE_HORIZONS, DIRECTION_PATH_HAZARD_HORIZONS,
    DIRECTION_PATH_INCREMENT_HORIZONS, DIRECTION_PATH_ARRAY_DTYPES,
    DIRECTION_PATH_HAZARD_MAX_CHUNK_ROWS)
DIRECTION_PATH_LOGIT_KEYS = ('direction_path_activity_logit', 'direction_path_quiet_up_logit',
    'direction_path_active_up_logit', 'direction_path_first_turn_hazard_logit',
    'direction_path_increment_nonzero_logit', 'direction_path_increment_up_logit')
_DIRECTION_PATH_SHAPES = ((len(TIMEFRAMES), len(DIRECTION_PATH_STATE_HORIZONS)),)*3 + (
    (len(TIMEFRAMES), len(DIRECTION_PATH_HAZARD_HORIZONS)),
    (len(DIRECTION_PATH_INCREMENT_HORIZONS),), (len(DIRECTION_PATH_INCREMENT_HORIZONS),))
_DIRECTION_PATH_ARRAYS = {
    'issue_ns': ('<i8', ()), 'source_rows': ('<i8', ()),
    'endpoint_source_rows': ('<i8', (len(DIRECTION_PATH_STATE_HORIZONS),)),
    **{k: ('|b1', (len(TIMEFRAMES), len(DIRECTION_PATH_STATE_HORIZONS))) for k in ('state_activity', 'state_activity_known', 'state_up', 'state_direction_known')},
    'first_event_observed': ('|b1', (5,)), 'first_event_time_ns': ('<i8', (5,)),
    'first_event_source_rows': ('<i8', (5,)), 'first_event_id': ('|S64', (5,)),
    'risk_known_through_ns': ('<i8', (5,)), 'issue_direction_known': ('|b1', (5,)),
    'increment_sign': ('|i1', (len(DIRECTION_PATH_INCREMENT_HORIZONS),)),
    'increment_known': ('|b1', (len(DIRECTION_PATH_INCREMENT_HORIZONS),)),
    'increment_move_price': ('<f8', (len(DIRECTION_PATH_INCREMENT_HORIZONS),)),
    **{k: ('|b1', (5,)) for k in ('current_activity', 'current_activity_known', 'current_up', 'current_direction_known')},
    'current_increment_sign': ('|i1', ()), 'current_increment_known': ('|b1', ())}
# Dtypes/grids belong to the target owner; only consumer tail shapes live here.
_DIRECTION_PATH_ARRAYS = {k:(DIRECTION_PATH_ARRAY_DTYPES[k],tail) for k,(_,tail) in _DIRECTION_PATH_ARRAYS.items()}


def _direction_path_target_contract():
    from gx1.contracts.market_state_native_m5_targets_v1 import direction_path_target_contract
    return direction_path_target_contract()


def _direction_path_array_headers(truth, chunk_rows=96):
    """Hash C-order array bytes without a full-population bytes/cast allocation."""
    _native_future_state_need(type(chunk_rows) is int and 0 < chunk_rows <= 4096, 'DIRECTION_PATH_CHUNK')
    result = {}
    for key in _DIRECTION_PATH_ARRAYS:
        a = truth[key]; digest = hashlib.sha256()
        for start in range(0, len(a), chunk_rows):
            digest.update(memoryview(np.ascontiguousarray(a[start:start+chunk_rows])).cast('B'))
        result[key] = {'shape': list(a.shape), 'dtype': a.dtype.str, 'sha256': digest.hexdigest()}
    return result


def direction_path_task_contract(*, base_task_contract, base_target_certificate,
        base_fit_statistics, source_refs, array_headers, lower_ns):
    """Bind the prior published target certificate and exact old50 population."""
    from gx1.contracts import native_m5_low_adverse_targets_v1 as base
    task, cert, stats = base.require_joint_model_data(base_task_contract, base_target_certificate, base_fit_statistics)
    _native_future_state_need(lower_ns == task['lower_ns'], 'DIRECTION_PATH_BASE_LOWER')
    return require_direction_path_task(_native_prior_seal({
        'schema_version': DIRECTION_PATH_SCHEMA + '_task', 'model_function': DIRECTION_PATH_MODEL_FUNCTION,
        'target_contract': _direction_path_target_contract(),
        'base_joint_task_contract_sha256': task['contract_sha256'],
        'base_joint_target_certificate_sha256': cert['contract_sha256'],
        'base_joint_fit_statistics_sha256': stats['contract_sha256'],
        **{k: task[k] for k in ('rows', 'lower_ns', 'fit_cutoff_ns', 'issue_ns_sha256', 'source_rows_sha256')},
        'source_refs': source_refs, 'array_headers': array_headers,
        'timeframes': list(TIMEFRAMES), 'nominal_batch_rows': 96, 'training_admitted': False}))


def require_direction_path_task(value):
    from gx1.contracts import native_m5_low_adverse_targets_v1 as base
    need = _native_future_state_need
    keys = {'schema_version', 'model_function', 'target_contract', 'base_joint_task_contract_sha256',
        'base_joint_target_certificate_sha256', 'base_joint_fit_statistics_sha256', 'rows', 'lower_ns',
        'fit_cutoff_ns', 'issue_ns_sha256', 'source_rows_sha256', 'source_refs', 'array_headers',
        'timeframes', 'nominal_batch_rows', 'training_admitted', 'contract_sha256'}
    need(type(value) is dict and set(value) == keys and value['contract_sha256'] ==
        _dynamic_sha({k:v for k,v in value.items() if k != 'contract_sha256'}), 'DIRECTION_PATH_TASK_SEAL')
    need(value['schema_version'] == DIRECTION_PATH_SCHEMA+'_task'
        and value['model_function'] == DIRECTION_PATH_MODEL_FUNCTION
        and value['target_contract'] == _direction_path_target_contract()
        and value['timeframes'] == list(TIMEFRAMES) and type(value['nominal_batch_rows']) is int
        and value['nominal_batch_rows'] == 96 and value['training_admitted'] is False, 'DIRECTION_PATH_TASK_IDENTITY')
    n, lo, hi = (value[k] for k in ('rows','lower_ns','fit_cutoff_ns'))
    need(type(n) is int and n > 0 and type(lo) is int and type(hi) is int
        and 0 < lo < hi <= int(np.datetime64('2026-01-01','ns').astype(np.int64))
        and lo % 300_000_000_000 == hi % 300_000_000_000 == 0, 'DIRECTION_PATH_TRAIN_POPULATION')
    for k in ('issue_ns_sha256','source_rows_sha256','base_joint_task_contract_sha256',
              'base_joint_target_certificate_sha256','base_joint_fit_statistics_sha256'):
        need(base._hash(value[k]), 'DIRECTION_PATH_TASK_HASH:'+k)
    need(type(value['source_refs']) is dict and set(value['source_refs']) ==
        {'native_source','direction_path_target_arrays','direction_path_target_certificate'}, 'DIRECTION_PATH_SOURCE_ROLES')
    for ref in value['source_refs'].values(): base._ref(ref)
    headers = value['array_headers']
    need(type(headers) is dict and set(headers) == set(_DIRECTION_PATH_ARRAYS), 'DIRECTION_PATH_HEADER_KEYS')
    for key, (dtype, tail) in _DIRECTION_PATH_ARRAYS.items():
        h = headers[key]
        need(type(h) is dict and set(h) == {'shape','dtype','sha256'} and h['shape'] == [n,*tail]
            and h['dtype'] == dtype and base._hash(h['sha256']), 'DIRECTION_PATH_HEADER:'+key)
    need(all(headers[k]['sha256'] == value[k+'_sha256'] for k in ('issue_ns','source_rows')), 'DIRECTION_PATH_AXES')
    return json.loads(json.dumps(value, allow_nan=False))


def _direction_path_truth(truth, *, rows, fold_upper_ns):
    """Validate compact labels only; dense risk arrays are bounded owner projections."""
    need = _native_future_state_need; tick = 300_000_000_000
    need(type(truth) is dict and type(fold_upper_ns) is int and fold_upper_ns > 0, 'DIRECTION_PATH_TRUTH')
    need(type(rows) is int and 0 < rows <= DIRECTION_PATH_HAZARD_MAX_CHUNK_ROWS, 'DIRECTION_PATH_TRUTH_CHUNK_BOUND')
    for k,(dtype,tail) in _DIRECTION_PATH_ARRAYS.items():
        a = truth.get(k)
        need(isinstance(a,np.ndarray) and a.dtype.str == dtype and a.shape == (rows,*tail), 'DIRECTION_PATH_TRUTH:'+k)
    issue = truth['issue_ns']; ak,a,dk,u = (truth[k] for k in
        ('state_activity_known','state_activity','state_direction_known','state_up'))
    endpoint = issue[:,None] + np.asarray(DIRECTION_PATH_STATE_HORIZONS,np.int64)[None]*60_000_000_000
    need(rows > 0 and np.all(issue > 0) and np.all(issue % tick == 0) and np.all(np.diff(issue) > 0)
        and np.all(issue < fold_upper_ns) and np.all(truth['source_rows'] >= 0)
        and np.all(np.diff(truth['source_rows']) > 0), 'DIRECTION_PATH_ISSUE_AXIS')
    need(not np.any(a & ~ak) and not np.any(u & ~dk)
        and not np.any((ak|dk) & (endpoint[:,None,:] >= fold_upper_ns))
        and not np.any((ak|dk) & (truth['endpoint_source_rows'][:,None,:] <= truth['source_rows'][:,None,None])), 'DIRECTION_PATH_STATE_MATURITY')
    known = truth['increment_known']; sign = truth['increment_sign']; move = truth['increment_move_price']
    need(np.isin(sign,(-1,0,1)).all() and np.all(sign[~known] == 0)
        and np.isfinite(move[known]).all() and np.array_equal(np.sign(move[known]).astype(np.int8),sign[known])
        and not np.any(known & ((issue[:,None] + np.asarray(DIRECTION_PATH_INCREMENT_HORIZONS,np.int64)[None]*60_000_000_000) >= fold_upper_ns)), 'DIRECTION_PATH_INCREMENT_DOMAIN')
    seen = truth['first_event_observed']; event = truth['first_event_time_ns']; risk = truth['risk_known_through_ns']
    origin = issue[:,None]; max_end = origin + DIRECTION_PATH_HAZARD_HORIZONS[-1]*60_000_000_000
    need(np.all(np.where(truth['issue_direction_known'],risk >= origin,risk == -1))
        and np.all(risk <= max_end) and np.all(risk < fold_upper_ns)
        and not np.any(seen & ~truth['issue_direction_known'])
        and np.all(event[seen] > np.broadcast_to(origin,event.shape)[seen])
        and np.all(event[seen] <= risk[seen]) and np.all(event[seen] % tick == 0)
        and np.all(event[~seen] == -1) and np.all(truth['first_event_source_rows'][seen] >= 0)
        and np.all(truth['first_event_id'][seen] != b'') and np.all(truth['first_event_id'][~seen] == b''),
        'DIRECTION_PATH_FIRST_EVENT_DOMAIN')
    need(np.array_equal(truth['issue_direction_known'],truth['current_direction_known'])
        and not np.any(truth['current_activity'] & ~truth['current_activity_known'])
        and not np.any(truth['current_up'] & ~truth['current_direction_known'])
        and np.isin(truth['current_increment_sign'],(-1,0,1)).all(), 'DIRECTION_PATH_CURRENT_DOMAIN')
    return ak,a,dk,u


def _direction_path_hazard_truth(truth, row_selection=None):
    from gx1.contracts.market_state_native_m5_targets_v1 import direction_path_hazard_truth
    return direction_path_hazard_truth(truth, row_selection=row_selection)


def direction_path_fit_statistics(*, direction_truth, direction_path_task_contract,
        base_joint_fit_statistics, chunk_rows=96):
    task = require_direction_path_task(direction_path_task_contract); need = _native_future_state_need
    need(base_joint_fit_statistics['contract_sha256'] == task['base_joint_fit_statistics_sha256'], 'DIRECTION_PATH_BASE_STATISTICS')
    n = task['rows']; need(type(chunk_rows) is int and 0 < chunk_rows <= 4096, 'DIRECTION_PATH_CHUNK')
    need(_direction_path_array_headers(direction_truth,chunk_rows) == task['array_headers'], 'DIRECTION_PATH_MATERIALIZED_HEADERS')
    counts = {k:np.zeros((*shape,2),np.int64) for k,shape in zip(DIRECTION_PATH_LOGIT_KEYS,_DIRECTION_PATH_SHAPES)}
    state_counts=np.zeros(_DIRECTION_PATH_SHAPES[0],np.int64)
    hazard_counts=np.zeros(_DIRECTION_PATH_SHAPES[3],np.int64)
    increment_counts=np.zeros(_DIRECTION_PATH_SHAPES[4],np.int64)
    for start in range(0,n,chunk_rows):
        stop=min(start+chunk_rows,n); batch={k:direction_truth[k][start:stop] for k in _DIRECTION_PATH_ARRAYS}
        ak,a,dk,u=_direction_path_truth(batch,rows=stop-start,fold_upper_ns=task['fit_cutoff_ns'])
        hazard=_direction_path_hazard_truth(batch); risk,event=hazard['hazard_risk'],hazard['hazard_event']
        ik=batch['increment_known']; nonzero=batch['increment_sign']!=0; iup=batch['increment_sign']>0
        masks=(ak,ak&~a&dk,ak&a&dk,risk,ik,ik&nonzero); labels=(a,u,u,event,nonzero,iup)
        for key,mask,label in zip(DIRECTION_PATH_LOGIT_KEYS,masks,labels):
            counts[key][...,0]+=(mask&~label).sum(axis=0,dtype=np.int64)
            counts[key][...,1]+=(mask&label).sum(axis=0,dtype=np.int64)
        state_counts+=(ak|dk).sum(axis=0,dtype=np.int64);hazard_counts+=risk.sum(axis=0,dtype=np.int64);increment_counts+=ik.sum(axis=0,dtype=np.int64)
    # Chunk boundaries must not hide duplicate/out-of-order issues or source rows.
    need(np.all(np.diff(direction_truth['issue_ns'])>0) and np.all(np.diff(direction_truth['source_rows'])>0)
        and np.all(direction_truth['issue_ns']>=task['lower_ns']), 'DIRECTION_PATH_FULL_AXES')
    probabilities={};logits={};statuses={}
    for k,c in counts.items():
        p=(c[...,1]+1)/(c.sum(axis=-1)+2)
        probabilities[k]=p.tolist();logits[k]=(np.log(p)-np.log1p(-p)).astype(np.float32).astype(np.float64).tolist()
        statuses[k]=np.where(c.sum(axis=-1)>0,DYNAMIC_PRIOR_FITTED_STATUS,DYNAMIC_PRIOR_UNFITTED_STATUS).tolist()
    base_m=base_joint_fit_statistics['global_TRAIN_M']
    value=_native_prior_seal({'schema_version':DIRECTION_PATH_SCHEMA+'_FIT_statistics',
        'direction_path_task_contract_sha256':task['contract_sha256'],
        'base_joint_fit_statistics_sha256':task['base_joint_fit_statistics_sha256'],
        **{k:task[k] for k in ('rows','fit_cutoff_ns','issue_ns_sha256','source_rows_sha256')},
        'nominal_batch_rows':96,'prior_class_counts':{k:c.tolist() for k,c in counts.items()},
        'prior_probability_float64':probabilities,'factory_logits_float32':logits,'prior_fit_status':statuses,
        'state_union_known_counts':state_counts.tolist(),'hazard_risk_counts':hazard_counts.tolist(),
        'increment_known_counts':increment_counts.tolist(),'base_global_TRAIN_M':base_m,
        'global_TRAIN_M':base_m+int(state_counts.sum()+hazard_counts.sum()+increment_counts.sum()),
        'zero_support_policy':'UNFITTED_uniform_pseudocount_reference_not_fitted_or_learned',
        'prior_style':'canonical_Laplace_one_positive_plus1_total_plus2_no_label_pseudocounts',
        'input_normalization_refit':False,'SCORE_statistics':False,'TEST_rows':0,
        'target_statistics_fits':1,'training_admitted':False})
    return require_direction_path_statistics(value,direction_path_task_contract=task,base_joint_fit_statistics=base_joint_fit_statistics)


def require_direction_path_statistics(value, *, direction_path_task_contract, base_joint_fit_statistics):
    task=require_direction_path_task(direction_path_task_contract);need=_native_future_state_need
    keys={'schema_version','direction_path_task_contract_sha256','base_joint_fit_statistics_sha256','rows','fit_cutoff_ns',
        'issue_ns_sha256','source_rows_sha256','nominal_batch_rows','prior_class_counts','prior_probability_float64',
        'factory_logits_float32','prior_fit_status','state_union_known_counts','hazard_risk_counts','increment_known_counts',
        'base_global_TRAIN_M','global_TRAIN_M','zero_support_policy','prior_style','input_normalization_refit',
        'SCORE_statistics','TEST_rows','target_statistics_fits','training_admitted','contract_sha256'}
    need(type(value) is dict and set(value)==keys and value['contract_sha256']==_dynamic_sha({k:v for k,v in value.items() if k!='contract_sha256'}), 'DIRECTION_PATH_STATS_SEAL')
    need(value['schema_version']==DIRECTION_PATH_SCHEMA+'_FIT_statistics'
        and value['direction_path_task_contract_sha256']==task['contract_sha256']
        and value['base_joint_fit_statistics_sha256']==task['base_joint_fit_statistics_sha256']==base_joint_fit_statistics['contract_sha256']
        and all(value[k]==task[k] for k in ('rows','fit_cutoff_ns','issue_ns_sha256','source_rows_sha256','nominal_batch_rows')), 'DIRECTION_PATH_STATS_IDENTITY')
    n=task['rows'];counts={}
    for field in ('prior_class_counts','prior_probability_float64','factory_logits_float32','prior_fit_status'):
        need(type(value[field]) is dict and set(value[field])==set(DIRECTION_PATH_LOGIT_KEYS),'DIRECTION_PATH_PRIOR_KEYS')
    for k,shape in zip(DIRECTION_PATH_LOGIT_KEYS,_DIRECTION_PATH_SHAPES):
        c=np.asarray(value['prior_class_counts'][k]);need(c.shape==(*shape,2) and c.dtype.kind in 'iu'
            and np.all(c>=0) and np.all(c.sum(axis=-1)<=n),'DIRECTION_PATH_PRIOR_COUNTS')
        p=(c[...,1]+1)/(c.sum(axis=-1)+2);z=(np.log(p)-np.log1p(-p)).astype(np.float32).astype(np.float64)
        status=np.where(c.sum(axis=-1)>0,DYNAMIC_PRIOR_FITTED_STATUS,DYNAMIC_PRIOR_UNFITTED_STATUS).tolist()
        need(value['prior_probability_float64'][k]==p.tolist() and value['factory_logits_float32'][k]==z.tolist()
            and value['prior_fit_status'][k]==status,'DIRECTION_PATH_PRIOR_EXACT')
        counts[k]=c
    supports=[]
    for key,shape in (('state_union_known_counts',_DIRECTION_PATH_SHAPES[0]),
            ('hazard_risk_counts',_DIRECTION_PATH_SHAPES[3]),('increment_known_counts',_DIRECTION_PATH_SHAPES[4])):
        c=np.asarray(value[key]);need(c.shape==shape and c.dtype.kind in 'iu' and np.all(c>=0) and np.all(c<=n),'DIRECTION_PATH_SUPPORT_COUNTS');supports.append(c)
    a,q,s,h,c,u=(counts[k] for k in DIRECTION_PATH_LOGIT_KEYS)
    need(np.all(a.sum(-1)<=supports[0]) and np.all(q.sum(-1)<=a[...,0]) and np.all(s.sum(-1)<=a[...,1])
        and np.array_equal(h.sum(-1),supports[1]) and np.array_equal(c.sum(-1),supports[2])
        and np.array_equal(u.sum(-1),c[...,1]),'DIRECTION_PATH_SUPPORT_SUBSETS')
    need(type(value['base_global_TRAIN_M']) is int and value['base_global_TRAIN_M']==base_joint_fit_statistics['global_TRAIN_M']>0
        and type(value['global_TRAIN_M']) is int and value['global_TRAIN_M']==value['base_global_TRAIN_M']+sum(int(c.sum()) for c in supports)
        and value['zero_support_policy']=='UNFITTED_uniform_pseudocount_reference_not_fitted_or_learned'
        and value['prior_style']=='canonical_Laplace_one_positive_plus1_total_plus2_no_label_pseudocounts'
        and value['input_normalization_refit'] is value['SCORE_statistics'] is value['training_admitted'] is False
        and type(value['TEST_rows']) is int and value['TEST_rows']==0
        and type(value['target_statistics_fits']) is int and value['target_statistics_fits']==1, 'DIRECTION_PATH_FIXED_M_SCOPE')
    return json.loads(json.dumps(value,allow_nan=False))


def direction_path_objective_contract(*, direction_path_task_contract, base_joint_objective_contract):
    task=require_direction_path_task(direction_path_task_contract)
    return _native_prior_seal({'schema_version':DIRECTION_PATH_SCHEMA+'_objective','model_function':DIRECTION_PATH_MODEL_FUNCTION,
        'direction_path_task_contract_sha256':task['contract_sha256'],
        'base_joint_objective_contract_sha256':base_joint_objective_contract['contract_sha256'],
        'raw_scalar_outputs':50 + 3*len(TIMEFRAMES)*len(DIRECTION_PATH_STATE_HORIZONS)
            + len(TIMEFRAMES)*len(DIRECTION_PATH_HAZARD_HORIZONS) + 2*len(DIRECTION_PATH_INCREMENT_HORIZONS),'state_class_order':list(DYNAMIC_CLASS_ORDER),
        'state':'coarsened_fourstate_union_one_observation','hazard':'observed_at_risk_M5_bins_first_event_stops_risk',
        'increment':'known_ternary_DOWN_NEUTRAL_UP_one_observation',
        'numerator':'unaveraged_old50_plus_state_plus_hazard_plus_increment',
        'denominator':'frozen_full_TRAIN_M_old50_plus_state_union_plus_hazard_risk_plus_increment_known',
        'batch_loss':'(TRAIN_rows/96)*numerator/global_TRAIN_M_including_tail',
        'native20_diagnostic_views_only':True,'global_joint_path_law_claimed':False,
        'task_class_horizon_utility_weights':False,'future_metadata_as_model_input':False,'training_admitted':False})


def _direction_path_outputs(model_output):
    values=[model_output.get(k) for k in DIRECTION_PATH_LOGIT_KEYS];first=values[0];need=_native_future_state_need
    need(isinstance(first,torch.Tensor) and first.dtype in (torch.float32,torch.float64)
        and first.ndim==3 and first.shape[0]>0,'DIRECTION_PATH_OUTPUT_ROWS')
    for v,tail in zip(values,_DIRECTION_PATH_SHAPES):
        need(isinstance(v,torch.Tensor) and v.dtype==first.dtype and v.device==first.device
            and v.shape==(len(first),*tail) and bool(torch.isfinite(v).all()),'DIRECTION_PATH_OUTPUT_STORAGE')
    return values


def direction_path_log_probabilities(*, model_output):
    a,q,s,h,c,u=(v.to(torch.float64) for v in _direction_path_outputs(model_output));f=torch.nn.functional.logsigmoid
    state=torch.stack((f(-a)+f(-q),f(-a)+f(q),f(a)+f(-s),f(a)+f(s)),dim=-1)
    survival=torch.cumsum(f(-h),dim=-1);before=torch.cat((torch.zeros_like(survival[...,:1]),survival[...,:-1]),dim=-1)
    event=f(h)+before;cdf=torch.logcumsumexp(event,dim=-1)
    increment=torch.stack((f(c)+f(-u),f(-c),f(c)+f(u)),dim=-1)
    return {'state_log_probabilities':state,'hazard_log_survival':survival,'hazard_log_event_probability':event,
        'first_turn_log_CDF':cdf,'first_turn_CDF_logit':cdf-survival,'increment_log_probabilities':increment}


def direction_path_loss_sums(*, model_output, direction_truth, fold_upper_ns):
    values=_direction_path_outputs(model_output);n=len(values[0]);device=values[0].device
    ak,a,dk,u=(torch.as_tensor(v,device=device) for v in _direction_path_truth(direction_truth,rows=n,fold_upper_ns=fold_upper_ns))
    hazards=_direction_path_hazard_truth(direction_truth);risk,event=(torch.as_tensor(hazards[k],device=device) for k in ('hazard_risk','hazard_event'))
    # Training needs no survival/CDF tensor; only selected hazard BCE enters loss.
    za,zq,zs,_,zc,zu=(v.to(torch.float64) for v in values);f=torch.nn.functional.logsigmoid
    logp=torch.stack((f(-za)+f(-zq),f(-za)+f(zq),f(za)+f(-zs),f(za)+f(zs)),dim=-1)
    increment_logp=torch.stack((f(zc)+f(-zu),f(-zc),f(zc)+f(zu)),dim=-1)
    zero=sum(v.reshape(-1)[:0].sum().to(torch.float64) for v in values)
    both=ak&dk;only_a=ak&~dk;only_d=dk&~ak;label=a.long()*2+u.long()
    state_values=torch.zeros_like(values[0],dtype=torch.float64)
    state_values[both]=-logp[both].gather(1,label[both].unsqueeze(1)).squeeze(1)
    state_values[only_a]=torch.nn.functional.softplus(torch.where(a[only_a],-values[0][only_a],values[0][only_a]).to(torch.float64))
    mode_up=torch.logsumexp(logp[only_d][:,[1,3]],dim=-1);mode_down=torch.logsumexp(logp[only_d][:,[0,2]],dim=-1)
    state_values[only_d]=-torch.where(u[only_d],mode_up,mode_down)
    state_sum=state_values.sum()+zero
    hazard_sum=torch.nn.functional.softplus(torch.where(event[risk],-values[3][risk],values[3][risk]).to(torch.float64)).sum()+zero
    known=torch.as_tensor(direction_truth['increment_known'],device=device);sign=torch.as_tensor(direction_truth['increment_sign'],device=device)
    increment_sum=-increment_logp[known].gather(1,(sign[known].long()+1)[:,None]).sum()+zero
    numerator=state_sum+hazard_sum+increment_sum
    _native_future_state_need(bool(torch.isfinite(numerator)),'DIRECTION_PATH_FINITE_NUMERATOR')
    return {'numerator':numerator,'state_sum':state_sum,'hazard_sum':hazard_sum,'increment_sum':increment_sum,
        'state_loss_sums':state_values.sum(dim=0),'support_counts':{'state_union_known_counts':(ak|dk).sum(dim=0),
        'hazard_risk_counts':risk.sum(dim=0),'increment_known_counts':known.sum(dim=0)},'zero_loss_anchor':zero}


def direction_path_loss(*, model_output, truth, target_atr, target_known, fold_upper_ns,
        observation_contracts, fit_rms_atr, train_known_counts, train_state_known_counts,
        train_M, fit_rows, direction_truth, direction_path_task_contract, direction_path_fit_statistics,
        nominal_batch_rows=96):
    task=require_direction_path_task(direction_path_task_contract);need=_native_future_state_need
    base_m=int(train_state_known_counts[0].sum())+int(train_known_counts.sum())
    stats=require_direction_path_statistics(direction_path_fit_statistics,direction_path_task_contract=task,
        base_joint_fit_statistics={'contract_sha256':task['base_joint_fit_statistics_sha256'],'global_TRAIN_M':base_m})
    need(set(model_output)==_JOINT_STATE_PATH_OUTPUTS|set(DIRECTION_PATH_LOGIT_KEYS)
        and type(train_M) is int and train_M==stats['global_TRAIN_M'] and fit_rows==task['rows']
        and fold_upper_ns==task['fit_cutoff_ns'] and nominal_batch_rows==96,'DIRECTION_PATH_LOSS_IDENTITY')
    base=joint_state_path_loss(model_output={k:model_output[k] for k in _JOINT_STATE_PATH_OUTPUTS},truth=truth,
        target_atr=target_atr,target_known=target_known,fold_upper_ns=fold_upper_ns,observation_contracts=observation_contracts,
        fit_rms_atr=fit_rms_atr,train_known_counts=train_known_counts,train_state_known_counts=train_state_known_counts,
        train_M=base_m,fit_rows=fit_rows,nominal_batch_rows=nominal_batch_rows)
    extra=direction_path_loss_sums(model_output=model_output,direction_truth=direction_truth,fold_upper_ns=fold_upper_ns)
    for k,c in extra['support_counts'].items():
        need(bool((c<=torch.as_tensor(stats[k],device=c.device)).all()),'DIRECTION_PATH_BATCH_SUPPORT')
    observed=base['observed_denominator']+sum(int(c.sum()) for c in extra['support_counts'].values())
    numerator=base['numerator']+extra['numerator']
    return {'loss':(fit_rows/96)*numerator/train_M if observed else None,'numerator':numerator,'old50_sum':base['numerator'],
        **{k:extra[k] for k in ('state_sum','hazard_sum','increment_sum','support_counts')},
        'base_joint':base,'direction_path':extra,'observed_denominator':observed,'frozen_TRAIN_M':train_M,
        'zero_loss_anchor':base['zero_loss_anchor']+extra['zero_loss_anchor'],
        'all_null_batch':not bool(observed),'skip_update':not bool(observed),'optimizer_step_allowed':bool(observed)}
