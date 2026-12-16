"""Same-TRAIN comparison for frozen SCI005 and isolated whole-H1 S-only output."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from gx1.audit import native_m5_price_fact_evidence_v1 as price
from gx1.audit.native_future_state_accuracy_bias_metrics_v1 import digest, exact_auc
from gx1.contracts import native_m5_price_fact_order_execution_v1 as control
from gx1.contracts.native_m5_price_fact_targets_v1 import PRICE_FACT_HORIZONS

ROWS, BATCH = 354550, 96
RANK_LEADS = (5, 15, 60, 240, 1440)
RANK_COLUMNS = tuple(PRICE_FACT_HORIZONS.index(lead) for lead in RANK_LEADS)
AXES = ('issue_ns', 'source_rows')
JOINT_KEYS = ('activity_logits', 'certifiability_logits', 'side_logits',
              'joint_path_mean_atr', 'joint_path_prediction_valid')
STATE_KEYS = ('A', 'C', 'S')
PRICE_ARMS = {'model': 'SCI005', 'own_INITIAL_F32': 'own_INITIAL_F32',
              'frozen_TRAIN_F64': 'frozen_TRAIN_F64'}
METRICS = ('ternary_NLL', 'ternary_Brier', 'MSE_over_TRAIN_RMS_squared')
RESULT_PREFIX_BYTES = 2 * 1024 * 1024


def _need(condition, reason):
    if not bool(condition):
        raise ValueError('WHOLE_H1_SCIENTIFIC_SCORE_' + reason)


def input_bindings():
    """Expose immutable archived TRAIN metadata without opening a prediction or truth."""
    return {}, list(control.CONTROL.values())


def _archived_section(prefix, name):
    marker = f'\n    "{name}": '
    _need(prefix.count(marker) == 1, 'EXACT_ARCHIVED_SECTION:' + name)
    offset = prefix.index(marker) + len(marker)
    value, _ = json.JSONDecoder().raw_decode(prefix, offset)
    _need(type(value) is dict, 'ARCHIVED_OBJECT:' + name)
    return value


def read_archived():
    """Authenticate the original RESULT once, keeping only its small TRAIN readout prefix."""
    plan, _ = control.control_metadata()
    binding = control.CONTROL['result']
    with Path(binding['path']).open('rb') as stream:
        prefix = stream.read(RESULT_PREFIX_BYTES)
        sha = hashlib.sha256(prefix)
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            sha.update(chunk)
    _need(sha.hexdigest() == binding['sha256'], 'SCI005_RESULT_SHA')
    prefix = prefix.decode('ascii')
    prediction = _archived_section(prefix, 'prediction')
    joint = _archived_section(prefix, 'base_joint50_metrics')
    archived_price = _archived_section(prefix, 'price_fact_metrics')
    calendar = _archived_section(prefix, 'auxiliary_ablation_measurements')
    rank = calendar['calendar_rank']
    task = plan['metadata']['model_contract']['price_fact_task_contract']
    _need(all(report['rows'] == ROWS for report in (joint, archived_price, rank))
          and list(PRICE_FACT_HORIZONS) == archived_price['query_minutes'] == rank['query_minutes']
          and calendar['calendar_months'] == archived_price['calendar_months']
          and all(prediction['array_headers'][key]['sha256'] == task[key + '_sha256'] for key in AXES)
          and joint['references']['model_F32'] == joint['references']['own_INITIAL_F32'],
          'MATCHED_SCI005_TRAIN_READOUT')
    pooled = archived_price['current_phase_quality']['primary']
    return {'result': binding, 'prediction': prediction['arrays'], 'headers': prediction['array_headers'],
            'calendar_months': calendar['calendar_months'], 'price_task_sha': archived_price['task_contract_sha256'],
            'price_statistics_sha': archived_price['fit_statistics_sha256'], 'price_rank': rank,
            'price_pooled': {label: pooled[key]['all_price_known'] for key, label in PRICE_ARMS.items()},
            'joint': joint}


def _month_rank(logits, positive, months):
    """Pair-weighted rank conditioned on UTC issue month, with exact logit ties."""
    by_month = {}
    keys, starts, sizes = np.unique(months, return_index=True, return_counts=True)
    for month, start, size in zip(keys, starts, sizes):
        take = slice(start, start + size)
        labels = positive[take]
        up = int(labels.sum())
        down = len(labels) - up
        by_month[str(month)] = {'DOWN': down, 'UP': up, 'pairs': down * up,
                                'AUC': exact_auc(logits[take], labels)}
    supported = [cell for cell in by_month.values() if cell['pairs']]
    pairs = sum(cell['pairs'] for cell in supported)
    return {'AUC': math.fsum(cell['pairs'] * cell['AUC'] for cell in supported) / pairs if pairs else None,
            'pairs': pairs, 'supported_months': len(supported), 'months': by_month}


def _price_batch(net, known, output, rms):
    _need(np.isfinite(net[known]).all() and np.isnan(net[~known]).all(), 'PRICE_OUTCOME_MASK')
    y = np.where(known, net, 0.)
    labels = np.sign(y).astype(np.int64) + 1
    mean, nonzero, up = (output[key].astype(np.float64) for key in price.OUTPUT_KEYS)
    logp = price._logs(nonzero, up)
    nll = -np.take_along_axis(logp, labels[..., None], axis=2)[..., 0]
    brier = np.square(np.exp(logp) - np.eye(3)[labels]).sum(axis=-1)
    normalized_squared_error = np.square((mean - y) / rms)
    totals = np.stack([np.where(known, value, 0.).sum(axis=0, dtype=np.float64)
                       for value in (nll, brier, normalized_squared_error)])
    _need(np.isfinite(totals).all(), 'FINITE_PRICE_PROPER_SCORES')
    counts = np.stack([(known & (labels == label)).sum(axis=0, dtype=np.int64) for label in range(3)])
    return counts, totals


def _price_cell(rows, votes, totals):
    count = int(votes.sum())
    return {'known_count': count, 'UNKNOWN': rows - count, 'class_counts_down_zero_up': votes.tolist(),
            **{key: float(value / count) if count else None for key, value in zip(METRICS, totals)}}


def _joint_output_shapes(n):
    return {key: (n, 5) for key in JOINT_KEYS[:3]} | {key: (n, 5, 7) for key in JOINT_KEYS[3:]}


class TrainComparison:
    """Consume a single canonical frozen forward pass. Keep only ranking and joint50 arrays."""

    def __init__(self, ctx, archived):
        self.ctx, self.archived = ctx, archived
        self.rows = ctx['rows']
        truth = ctx['price_truth']
        _need(self.rows == ROWS and all(
            truth[key].shape == (ROWS,) and truth[key].dtype == np.int64
            and np.all(np.diff(truth[key]) > 0) and np.array_equal(truth[key], ctx['target'][key])
            and digest(truth[key]) == archived['headers'][key]['sha256'] for key in AXES), 'MATCHED_TRAIN_AXES')
        _need(ctx['price_task']['contract_sha256'] == archived['price_task_sha']
              and ctx['price_statistics']['contract_sha256'] == archived['price_statistics_sha'], 'MATCHED_PRICE_CONTRACT')
        self.months = truth['issue_ns'].astype('datetime64[ns]').astype('datetime64[M]').astype(str)
        future_limit = ctx['price_task']['fit_cutoff_ns']
        _need(np.unique(self.months).tolist() == archived['calendar_months'] and truth['issue_ns'][-1] < future_limit,
              'MATCHED_TRAIN_CALENDAR')
        self.rms = np.asarray(ctx['price_statistics']['RMS_bps_float64'], dtype=np.float64)
        width = len(PRICE_FACT_HORIZONS)
        _need(self.rms.shape == (width,) and np.all(np.isfinite(self.rms) & (self.rms > 0))
              and truth['net_change_bps'].shape == truth['net_price_known'].shape == (ROWS, width)
              and truth['net_change_bps'].dtype == np.float64 and truth['net_price_known'].dtype == np.bool_,
              'MATCHED_PRICE_TRUTH_SHAPE_AND_SCALE')
        self.joint = {key: np.empty(shape, dtype=np.bool_ if key == JOINT_KEYS[-1] else np.float32)
                      for key, shape in _joint_output_shapes(ROWS).items()}
        self.price_up = np.empty((ROWS, len(RANK_LEADS)), np.float32)
        self.counts = np.zeros((3, width), np.int64)
        self.sums = np.zeros((3, width), np.float64)
        self.cursor = 0

    def add(self, left, output):
        """Consume a canonical B96 or final B22 NumPy batch without retaining full price heads."""
        _need(type(left) is int and left == self.cursor < self.rows, 'EXACT_BATCH_CURSOR')
        stop = min(left + BATCH, self.rows)
        n = stop - left
        take = slice(left, stop)
        shapes = _joint_output_shapes(n) | {key: (n, len(PRICE_FACT_HORIZONS)) for key in price.OUTPUT_KEYS}
        for key, shape in shapes.items():
            array = output[key]
            _need(isinstance(array, np.ndarray) and array.shape == shape
                  and (array.dtype == np.bool_ and array.all() if key == JOINT_KEYS[-1]
                       else array.dtype == np.float32 and np.isfinite(array).all()), 'EXACT_F32_FORECAST:' + key)
        truth = self.ctx['price_truth']
        net = truth['net_change_bps'][take]
        known = truth['net_price_known'][take]
        end = truth['issue_ns'][take, None] + np.asarray(PRICE_FACT_HORIZONS) * 60_000_000_000
        _need(not np.any(known & (end >= self.ctx['price_task']['fit_cutoff_ns'])), 'PRICE_TARGET_NOT_MATURE_IN_TRAIN')
        counts, sums = _price_batch(net, known, output, self.rms)
        self.counts += counts
        self.sums += sums
        for key, array in self.joint.items():
            array[take] = output[key]
        self.price_up[take] = output['net_price_up_logit'][:, RANK_COLUMNS]
        self.cursor = stop

    def finish(self):
        _need(self.cursor == self.rows, 'COMPLETE_TRAIN_PREFIX_REQUIRED')
        return {'schema_version': 'gx1_native_m5_whole_h1_scientific_TRAIN_comparison_v1',
                'rows': self.rows, 'historical_result': self.archived['result'],
                'historical_prediction_archive': self.archived['prediction'],
                'axis_proof': {key: self.archived['headers'][key]['sha256'] for key in AXES},
                'price': self._finish_price(), 'joint50': self._finish_joint(),
                'fit_calls': 0, 'optimizer_updates': 0, 'test_data_used': False,
                'score_rows': 0, 'economic_edge_proven': False}

    def _finish_price(self):
        price_per_lead = {str(lead): _price_cell(self.rows, self.counts[:, index], self.sums[:, index])
                          for index, lead in enumerate(PRICE_FACT_HORIZONS)}
        pooled = _price_cell(self.rows * len(PRICE_FACT_HORIZONS), self.counts.sum(axis=1), self.sums.sum(axis=1))
        baselines = {}
        for arm, old in self.archived['price_pooled'].items():
            _need(all(pooled[key] == old[key] for key in ('known_count', 'class_counts_down_zero_up'))
                  and old['normalized_known_count'] == pooled['known_count'], 'MATCHED_POOLED_PRICE_SUPPORT')
            baselines[arm] = {key: old[key] for key in METRICS}
        old_rank = self.archived['price_rank']
        _need(self.counts.T.tolist() == old_rank['per_lead_class_counts_DOWN_EXACT_ZERO_UP'], 'MATCHED_ALL_PRICE_LEAD_SUPPORT')
        ranks = {}
        truth = self.ctx['price_truth']
        for j, lead in enumerate(RANK_LEADS):
            column = RANK_COLUMNS[j]
            net = truth['net_change_bps'][:, column]
            valid = truth['net_price_known'][:, column] & (net != 0.)
            rank = _month_rank(self.price_up[valid, j], net[valid] > 0., self.months[valid])
            old = old_rank['per_lead_within_month_summary'][str(lead)]
            _need(rank['pairs'] == old['within_month_positive_negative_pairs']
                  and rank['supported_months'] == old['both_classes_month_count'], 'MATCHED_PRICE_RANK_SUPPORT')
            ranks[str(lead)] = {'candidate': rank,
                                'SCI005_AUC': old['scores']['net_price_up_logit']['within_month_pair_weighted_AUC'],
                                'prior_AUC': 0.5 if rank['pairs'] else None}
        deltas = {arm: {key: pooled[key] - cell[key] for key in METRICS} for arm, cell in baselines.items()}
        return {'pooled_candidate': pooled, 'pooled_references': baselines, 'candidate_minus_reference': deltas,
                'per_lead_candidate': price_per_lead, 'UP_within_UTC_month': ranks}

    def _finish_joint(self):
        import torch
        from gx1.contracts import market_state_ta_integrated_objective_v1 as objective

        target, stats, task = (self.ctx[key] for key in ('target', 'statistics', 'task'))
        truth = target['state_truth']
        kwargs = {'fold_upper_ns': task['fit_cutoff_ns'], 'observation_contracts': task['observation_contracts'],
                  'observation_role': 'TRAIN'}
        masks = objective._joint_state_path_masks(truth, rows=self.rows, **kwargs)
        candidate = objective.joint_state_path_score_sums(
            model_output={key: torch.from_numpy(value) for key, value in self.joint.items()}, truth=truth,
            target_atr=target['target_atr'], target_known=target['target_mask'],
            fit_rms_atr=stats['fit_rms_atr_float64'], train_prior_probability=stats['state_probability_float64'], **kwargs)
        previous = self.archived['joint']
        refs = previous['references']
        _need(candidate['denominator'] == previous['global_TRAIN_M'] == stats['global_TRAIN_M']
              and all(candidate['observation_contract_sha256'] == cell['observation_contract_sha256']
                      for cell in refs.values()), 'MATCHED_JOINT50_CONTRACT')
        labels = {'A': truth['activity'], 'C': truth['side_known'], 'S': truth['side_up']}
        for key, task_key in zip(JOINT_KEYS, STATE_KEYS):
            header = self.archived['headers'][key]
            initial = np.asarray(stats['state_factory_logits_float32'][task_key], np.float32)
            _need(header['dtype'] == '<f4' and header['shape'] == [self.rows, 5]
                  and digest(np.broadcast_to(initial, (self.rows, 5))) == header['sha256'],
                  'ARCHIVED_SCI005_JOINT50_CONSTANT_FORECAST:' + task_key)
        geometry = {}
        for j, tf in enumerate(candidate['timeframes']):
            cell = candidate['per_tf'][tf]
            support = _joint_support(truth, masks, j)
            ranks = {}
            for key, output_key in zip(STATE_KEYS, JOINT_KEYS):
                valid = masks[key][:, j]
                binary = cell['binary'][key]
                _need(all(all(binary[field] == ref['per_tf'][tf]['binary'][key][field]
                              for field in ('known_count', 'true_positive_count', 'true_negative_count', 'unique_target_starts'))
                          for ref in refs.values()), 'MATCHED_NATIVE_STATE_SUPPORT:' + tf + ':' + key)
                rank = _month_rank(self.joint[output_key][valid, j], labels[key][valid, j], self.months[valid])
                ranks[key] = {'candidate': rank, 'SCI005_AUC': 0.5 if rank['pairs'] else None,
                              'prior_AUC': 0.5 if rank['pairs'] else None}
            _need(cell['geometry4']['count'] == sum(support[key] for key in ('QUIET', 'DOWN', 'UP', 'ACTIVE_side_UNKNOWN'))
                  and sum(support.values()) == self.rows and all(
                      cell['geometry4']['count'] == ref['per_tf'][tf]['geometry4']['count']
                      and [v['known_count'] for v in cell['continuous']]
                      == [v['known_count'] for v in ref['per_tf'][tf]['continuous']] for ref in refs.values()),
                  'MATCHED_NATIVE_GEOMETRY_SUPPORT:' + tf)
            geometry[tf] = {'support': support, 'A_C_S_within_UTC_month': ranks}
        return {'candidate': candidate, 'references': {'SCI005': refs['model_F32'],
                'own_INITIAL_F32': refs['own_INITIAL_F32'], 'frozen_TRAIN_F64': refs['frozen_TRAIN_F64']},
                'per_tf_support_and_rank': geometry, 'whole_H1_conditional_side_TF': 'H1'}


def _joint_support(truth, masks, j):
    active_known, certifiable, side_known = (masks[key][:, j] for key in STATE_KEYS)
    active = truth['activity'][:, j]
    up = truth['side_up'][:, j]
    return {'DOWN': int((side_known & ~up).sum()), 'UP': int((side_known & up).sum()),
            'QUIET': int((active_known & ~active).sum()),
            'ACTIVE_side_UNKNOWN': int((certifiable & ~side_known).sum()),
            'activity_UNKNOWN': int((~active_known).sum()),
            'ACTIVE_observation_UNKNOWN': int((active_known & active & ~certifiable).sum())}
