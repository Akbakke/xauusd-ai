"""Censor-aware native M5 first-hit research; no IO, CLI, launch or Entry rule.

The probability model uses only the matched issue-available feature view and a
declared forecast lead. Actual gaps, target maturity and availability are loss
metadata. Conditional independent censoring and predictive calibration remain
unproven; this component does not establish unconditional probabilities.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import json
import math
from types import MappingProxyType

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from gx1.audit import native_m5_price_path_dataset_v1 as dataset
from gx1.contracts.market_state_native_m5_targets_v1 import issue_path_contract
from gx1.contracts.xau_tape_provenance_v1 import scheduled_weekly_closure_mask
from gx1.models import native_m5_price_path_research_v1 as matched
from gx1.models.entry_v10.entry_v10_ctx_hybrid_transformer import _sequence_readout

SCHEMA = 'gx1_native_m5_price_path_survival_v1'
LEADS = (1, 3, 12, 48, 288)
KINDS = ('UP', 'DOWN', 'ACT', 'SIDE')
TRAJECTORIES = ('UP', 'DOWN', 'COMPETING')
TF = tuple(dataset.TIMEFRAMES)
TICK = dataset.TICK_NS
RISK_RECORD_FIELDS = ('row', 'horizon', 'quantile', 'kind', 'end_lead', 'event_lead', 'side', 'risk_cells')


def _need(ok, reason):
    if not bool(ok):
        raise ValueError('NATIVE_PATH_SURVIVAL_' + reason)


def recipe():
    return dataset._seal({'schema_version': SCHEMA + '_recipe',
        'matched_recipe_sha256': matched.recipe()['recipe_sha256'],
        'seed': matched.SEED, 'batch_rows': matched.BATCH_ROWS, 'passes': matched.PASSES,
        'TCN': copy.deepcopy(matched.TCN), 'decoder_width': matched.TCN['width'],
        'decoder': 'GELU(linear(TCN_latent_plus_static)+linear(declared_wall_lead_k_over_K))',
        'heads': 'independent free Linear32_to_1 per horizon quantile UP DOWN ACT SIDE; only finite supported FIT priors',
        'initial': 'zero private head weights; bias exact finite own FIT global risk-rate logit',
        'optimizer': copy.deepcopy(matched.recipe()['sequence_optimizer']),
        'gradient_clip_norm': matched.recipe()['gradient_clip_norm'],
        'loss': 'sum discrete first-hit Bernoulli NLL within each observed trajectory; mean over supported trajectories',
        'objective_scope': 'declared multitask composite of two marginal and one competing processes; not full joint price-path likelihood',
        'competing': 'ACT first either hit; SIDE conditioned on ACT only if unique first M5 bar direction',
        'same_bar': 'ACT event, SIDE unobserved, no direct gradient to private SIDE head',
        'calendar': issue_path_contract()['closure_contract'], 'wall_lead_slots': list(LEADS),
        'censoring': 'risk ends at first missing expected-open bar start or strict split boundary',
        'post_gap_occurrence': 'diagnostic only, never post-gap risk or known negative',
        'normalization': 'same original own-prefix matched-view normalization; no fresh normalization fit',
        'HPO': False, 'hold_rule': False, 'Entry_authority': False,
        'independent_censoring_proven': False, 'nested_quantile_CDF_monotonicity_enforced': False})


def _issue_axis(issue_ns):
    _need(isinstance(issue_ns, np.ndarray) and issue_ns.dtype == np.int64
          and issue_ns.ndim == 1 and len(issue_ns) > 0 and np.all(np.diff(issue_ns) > 0)
          and np.all(issue_ns > 0) and np.all(issue_ns % TICK == 0)
          and np.all(issue_ns < dataset.CUTOFF_NS)
          and np.all(issue_ns <= np.iinfo(np.int64).max - LEADS[-1] * TICK), 'PREDICTION_ISSUE_AXIS')


def prediction_clock(issue_ns):
    """Only declared issue time and weekly calendar enter forecast integration."""
    _issue_axis(issue_ns)
    starts = issue_ns[:, None] + np.arange(LEADS[-1], dtype=np.int64)[None] * TICK
    return ~scheduled_weekly_closure_mask(pd.to_datetime(starts.ravel(), utc=True)).reshape(starts.shape)


def _levels(document, fold_id):
    _need(document['schema_version'] == dataset.SCHEMA + '_fit_levels'
          and document['fold_id'] == fold_id and fold_id in dataset.FOLDS
          and document['contract_sha256'] == dataset._seal(
              {k: v for k, v in document.items() if k != 'contract_sha256'})['contract_sha256']
          and document['target_contract_sha256'] == issue_path_contract()['contract_sha256']
          and document['domain'] == 'strictly_positive_mfe_atr'
          and document['timeframes'] == list(TF) and document['side_order'] == ['UP', 'DOWN']
          and document['quantiles'] == [.25, .5, .75, .9]
          and document['level_names'] == ['q25', 'q50', 'q75', 'q90'], 'OWN_FIT_LEVELS')
    known = np.asarray(document['level_known'])
    values = np.asarray(document['levels_atr'], np.float64)
    _need(known.dtype == np.bool_ and known.shape == values.shape == (5, 2, 4)
          and np.isfinite(values[known]).all() and np.all(values[known] > 0)
          and np.isnan(values[~known]).all()
          and dataset.digest(values) == document['levels_array_sha256']
          and dataset.digest(known) == document['level_known_sha256'], 'FIT_LEVEL_VALUES')
    return known


def _array(value, shape, dtype, reason):
    _need(isinstance(value, np.ndarray) and value.shape == shape and value.dtype == dtype, reason)
    return value


def _ledger_seal(value):
    headers = {k: {'dtype': v.dtype.str, 'shape': list(v.shape), 'sha256': dataset.digest(v)}
               for k, v in value.items() if isinstance(v, np.ndarray)}
    metadata = {k: v for k, v in value.items() if not isinstance(v, np.ndarray) and k != 'ledger_sha256'}
    return dataset._seal({'metadata': metadata, 'array_headers': headers})['contract_sha256']


def risk_ledger(packet, *, fit_levels_document, fold_id, population_role, fold_upper_ns, rows=None):
    """Sparse observed-prefix trajectories; actual targets never become forecast inputs."""
    issue = packet['issue_ns']; _issue_axis(issue)
    n = len(issue); shape = (n, 5); event_shape = (n, 5, 2, 4)
    _need(packet['issue_path_contract'] == issue_path_contract()
          and packet['source_ref'] == fit_levels_document['native_source_ref']
          and population_role in ('FIT', 'SCORE') and type(fold_upper_ns) is int
          and fold_upper_ns % TICK == 0 and int(issue[-1]) < fold_upper_ns <= dataset.CUTOFF_NS,
          'LEDGER_SOURCE_SCOPE')
    known_levels = _levels(fit_levels_document, fold_id)
    cutoff = fit_levels_document['fit_cutoff_ns']
    _need(type(cutoff) is int and 0 < cutoff <= fold_upper_ns
          and cutoff == fit_levels_document['original_population']['upper_ns'], 'LEVEL_FIT_CUTOFF')
    if population_role == 'FIT':
        _need(cutoff == fold_upper_ns
              and dataset.digest(issue) == fit_levels_document['fit_issue_ns_sha256']
              and n == fit_levels_document['original_population']['rows'], 'EXACT_OWN_FIT_ISSUES')
    else:
        _need(fold_upper_ns > cutoff and np.all(issue >= cutoff), 'LATER_SCORE_ISSUES')
    selected = np.arange(n, dtype=np.int64) if rows is None else np.asarray(rows)
    _need(selected.dtype == np.int64 and selected.ndim == 1 and len(selected) > 0
          and np.all(np.diff(selected) > 0) and selected[0] >= 0 and selected[-1] < n, 'LEDGER_ROWS')
    expected_end = issue[:, None] + np.asarray(LEADS, np.int64)[None] * TICK
    endpoint = _array(packet['endpoint_ns'], shape, np.int64, 'ENDPOINT_AXIS')
    mature = _array(packet['path_mature'], shape, np.bool_, 'MATURITY_AXIS')
    full = _array(packet['path_observed'], shape, np.bool_, 'FULL_PATH_AXIS')
    scale = _array(packet['scale_known'], shape, np.bool_, 'SCALE_AXIS')
    prefix = _array(packet['prefix_observed_until_ns'], shape, np.int64, 'PREFIX_AXIS')
    gap = _array(packet['first_missing_open_ns'], shape, np.int64, 'GAP_AXIS')
    _need(np.array_equal(endpoint, expected_end) and np.array_equal(mature, endpoint < fold_upper_ns)
          and np.all(~full | (mature & (gap < 0) & (prefix == endpoint)))
          and np.all((gap >= 0) | (prefix == np.minimum(endpoint, fold_upper_ns - TICK)))
          and np.all(prefix >= issue[:, None])
          and np.all(prefix <= np.minimum(endpoint, fold_upper_ns - TICK))
          and np.all(prefix % TICK == 0)
          and np.all((gap < 0) | ((gap >= issue[:, None]) & (gap == prefix))),
          'EXACT_PREFIX_CENSOR_CLOCK')
    atr = _array(packet['atr_asof'], shape, np.float64, 'ATR_AXIS')
    atr_available = _array(packet['atr_asof_available_ns'], shape, np.int64, 'ATR_AVAILABILITY_AXIS')
    _need(np.array_equal(scale, np.isfinite(atr) & (atr > 0))
          and np.all(atr_available[scale] >= 0)
          and np.all(atr_available[scale] <= np.broadcast_to(issue[:, None], shape)[scale]), 'ISSUE_CAUSAL_ATR')
    e = packet['events']
    for key in ('hit', 'hit_known', 'first_hit_bar_known'):
        _array(e[key], event_shape, np.bool_, 'EVENT_' + key)
    for key in ('first_hit_interval_lower_ns', 'first_hit_interval_upper_ns', 'event_available_ns'):
        _array(e[key], event_shape, np.int64, 'EVENT_' + key)
    _array(e['censor_reason'], event_shape, np.int8, 'EVENT_REASON')
    hit, observed, first = e['hit'], e['hit_known'], e['first_hit_bar_known']
    hi, lo, available = (e[k] for k in ('first_hit_interval_upper_ns', 'first_hit_interval_lower_ns', 'event_available_ns'))
    allowed = np.broadcast_to(known_levels[None], event_shape) & scale[..., None, None]
    _need(np.all(~observed | allowed) and np.all(~hit | observed) and np.all(~first | hit)
          and np.all(available[~observed] == -1)
          and np.all(available[observed] > np.broadcast_to(issue[:, None, None, None], event_shape)[observed])
          and np.all(available[observed] < fold_upper_ns)
          and np.all(hi[hit] == available[hit])
          and np.all(hi[hit] <= np.broadcast_to(endpoint[..., None, None], event_shape)[hit])
          and np.all((hi - lo)[first] == TICK)
          and np.all(lo[first] >= np.broadcast_to(issue[:, None, None, None], event_shape)[first])
          and np.all(hi[first] <= np.broadcast_to(prefix[..., None, None], event_shape)[first])
          and np.all(lo[hit & ~first] == np.broadcast_to(gap[..., None, None], event_shape)[hit & ~first])
          and np.all(lo[hit & ~first] >= np.broadcast_to(issue[:, None, None, None], event_shape)[hit & ~first])
          and np.all(hi[hit & ~first] > lo[hit & ~first])
          and np.all((e['censor_reason'] == 0)[first])
          and np.all((e['censor_reason'] == 1)[hit & ~first]), 'EVENT_FACT_CLOCK')
    negative = observed & ~hit
    _need(np.all(np.broadcast_to(full[..., None, None], event_shape)[negative])
          and np.all(available[negative] == np.broadcast_to(endpoint[..., None, None], event_shape)[negative])
          and np.all(e['censor_reason'][negative] == 2), 'KNOWN_NEGATIVE_REQUIRES_WHOLE_PATH')
    qissue = issue[selected]; clock = prediction_clock(qissue)
    expected_full = np.stack([clock[:, :k].any(axis=1) for k in LEADS], axis=1) & mature[selected] & (gap[selected] < 0)
    _need(np.array_equal(full[selected], expected_full), 'FULL_PATH_MATCHES_COMPLETE_OPEN_PREFIX')
    prefix_lead = ((prefix[selected] - qissue[:, None]) // TICK).astype(np.int16)
    prefix_lead = np.minimum(prefix_lead, np.asarray(LEADS, np.int16)[None])
    chunks = {key: [] for key in ('row', 'horizon', 'quantile', 'kind', 'end_lead', 'event_lead', 'side', 'risk_cells')}
    post_gap = np.zeros((5, 2, 4), np.int64)
    no_risk = np.zeros((5, 4, 3), np.int64)
    for h, horizon in enumerate(LEADS):
        cumulative = np.cumsum(clock[:, :horizon], axis=1)
        for q in range(4):
            eligible = scale[selected, h]
            side_events = []
            for side in range(2):
                before = (hit[selected, h, side, q] & first[selected, h, side, q]
                          & (hi[selected, h, side, q] <= prefix[selected, h]))
                side_events.append(np.where(before, (hi[selected, h, side, q] - qissue) // TICK, -1))
                post_gap[h, side, q] = int((hit[selected, h, side, q] & ~before).sum())
            for kind in range(3):
                level_ready = bool(known_levels[h, kind, q]) if kind < 2 else bool(known_levels[h, :, q].all())
                if not level_ready:
                    continue
                if kind < 2:
                    event = side_events[kind]; side_label = np.full(len(selected), -1, np.int8)
                else:
                    a, b = side_events
                    event = np.where((a > 0) & (b > 0), np.minimum(a, b), np.maximum(a, b))
                    side_label = np.where((a > 0) & ((b < 0) | (a < b)), 1,
                                         np.where((b > 0) & ((a < 0) | (b < a)), 0, -1)).astype(np.int8)
                end = np.where(event > 0, event, prefix_lead[:, h]).astype(np.int16)
                cells = np.where(end > 0, cumulative[np.arange(len(selected)), np.maximum(end - 1, 0)], 0)
                active = eligible & (cells > 0)
                no_risk[h, q, kind] = int((eligible & ~active).sum())
                ev = event[active].astype(np.int16)
                local = np.flatnonzero(active)
                _need(np.all((ev < 0) | ((ev > 0) & (ev <= end[active])))
                      and np.all(clock[local[ev > 0], ev[ev > 0] - 1]), 'EVENT_ON_DECLARED_OPEN_RISK_BAR')
                values = (local.astype(np.int64), np.full(len(local), h, np.int8),
                          np.full(len(local), q, np.int8), np.full(len(local), kind, np.int8),
                          end[active], ev, side_label[active], cells[active].astype(np.int16))
                for key, value in zip(chunks, values): chunks[key].append(value)
    dtypes = (np.int64, np.int8, np.int8, np.int8, np.int16, np.int16, np.int8, np.int16)
    records = {key: np.concatenate(value) if value else np.empty(0, dtype=dtype)
               for (key, value), dtype in zip(chunks.items(), dtypes)}
    ledger = {'schema_version': SCHEMA + '_risk_ledger', 'fold_id': fold_id, 'population_role': population_role,
        'fold_upper_ns': fold_upper_ns, 'level_fit_cutoff_ns': cutoff,
        'levels_contract_sha256': fit_levels_document['contract_sha256'],
        'full_population_rows': n, 'full_issue_ns_sha256': dataset.digest(issue),
        'own_fit_issue_ns_sha256': fit_levels_document['fit_issue_ns_sha256'],
        'issue_rows': selected.copy(), 'issue_ns': qissue.copy(), **records,
        'post_gap_occurrence_diagnostic_counts': post_gap, 'zero_observed_risk_trajectories': no_risk,
        'unknown_scale_rows_by_TF': (~scale[selected]).sum(axis=0).astype(np.int64),
        'unsupported_level_coordinates': (~known_levels).sum(axis=1).astype(np.int64),
        'timeframes': list(TF), 'wall_lead_slots': list(LEADS), 'trajectory_kinds': list(TRAJECTORIES),
        'risk_cells_total': int(records['risk_cells'].sum()), 'trajectories': len(records['row']),
        'actual_future_metadata_as_forecast_input': False, 'post_gap_risk_cells': 0,
        'event_interval': 'known event_lead is the bar (issue+(lead-1)*5min,issue+lead*5min]',
        'target_packet_provenance': 'caller authenticates exact completed EVENTS population certificate; this pure helper performs no IO'}
    ledger['ledger_sha256'] = _ledger_seal(ledger)
    return ledger


def event_intervals(ledger):
    """Recover exact observed M5 bar bounds without inventing intrabar hit time."""
    hit = ledger['event_lead'] > 0
    upper = np.full(len(hit), -1, np.int64)
    upper[hit] = ledger['issue_ns'][ledger['row'][hit]] + ledger['event_lead'][hit].astype(np.int64) * TICK
    return np.where(hit, upper - TICK, -1), upper


@dataclass(frozen=True)
class _CompiledRiskBatches:
    arrays: object
    metadata_json: str
    record_order: np.ndarray
    offsets: np.ndarray
    parent_ledger_sha256: str
    batch_rows: int


def _locked_array(value):
    """Owned immutable bytes: callers cannot re-enable NumPy writeability."""
    value = np.ascontiguousarray(value)
    return np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape)


def compile_risk_batches(full_ledger, *, batch_rows=matched.BATCH_ROWS):
    """Copy, seal-check and index the full ledger exactly once, without a model."""
    _need(type(batch_rows) is int and batch_rows == matched.BATCH_ROWS, 'FIXED_RISK_BATCH_ROWS')
    expected = full_ledger['ledger_sha256']
    arrays = {key: _locked_array(value) for key, value in full_ledger.items() if isinstance(value, np.ndarray)}
    metadata = copy.deepcopy({key: value for key, value in full_ledger.items()
                              if not isinstance(value, np.ndarray) and key != 'ledger_sha256'})
    owned = {**metadata, **arrays}
    _need(expected == _ledger_seal(owned)
          and 'parent_ledger_sha256' not in metadata
          and np.array_equal(arrays['issue_rows'], np.arange(metadata['full_population_rows'], dtype=np.int64)),
          'COMPILE_FULL_IMMUTABLE_LEDGER')
    n = len(arrays['issue_ns']); _issue_axis(arrays['issue_ns'])
    record_row = arrays['row']
    _need(record_row.dtype == np.int64 and np.all((record_row >= 0) & (record_row < n))
          and all(arrays[key].shape == record_row.shape for key in RISK_RECORD_FIELDS), 'COMPILE_RECORD_AXES')
    count = (n + batch_rows - 1) // batch_rows
    batch = record_row // batch_rows
    order = np.argsort(batch, kind='stable').astype(np.int64)
    sizes = np.bincount(batch, minlength=count)
    offsets = np.concatenate((np.zeros(1, np.int64), np.cumsum(sizes, dtype=np.int64)))
    return _CompiledRiskBatches(MappingProxyType(arrays),
        json.dumps(metadata, sort_keys=True, separators=(',', ':'), allow_nan=False),
        _locked_array(order), _locked_array(offsets), expected, batch_rows)


def slice_risk_batch(compiled, batch_id):
    """Bounded local-row remap and seal; never rehash or inspect full-population arrays."""
    _need(isinstance(compiled, _CompiledRiskBatches) and type(batch_id) is int
          and 0 <= batch_id < len(compiled.offsets) - 1, 'RISK_BATCH_ID')
    start = batch_id * compiled.batch_rows
    stop = min(start + compiled.batch_rows, len(compiled.arrays['issue_ns']))
    take = compiled.record_order[compiled.offsets[batch_id]:compiled.offsets[batch_id + 1]]
    value = json.loads(compiled.metadata_json)
    value.update(parent_ledger_sha256=compiled.parent_ledger_sha256,
                 batch_scope='bounded_slice_of_immutable_full_ledger', batch_id=batch_id,
                 batch_start_row=start, batch_stop_row=stop)
    for key in ('issue_rows', 'issue_ns'):
        value[key] = compiled.arrays[key][start:stop]
    for key in RISK_RECORD_FIELDS:
        selected = compiled.arrays[key][take]
        value[key] = _locked_array(selected - start if key == 'row' else selected)
    diagnostic_keys = ('post_gap_occurrence_diagnostic_counts', 'zero_observed_risk_trajectories',
                       'unknown_scale_rows_by_TF', 'unsupported_level_coordinates')
    value['parent_diagnostics'] = {'scope': 'full_parent_ledger_not_batch_counts',
        **{key: compiled.arrays[key].tolist() for key in diagnostic_keys}}
    value['risk_cells_total'] = int(value['risk_cells'].sum())
    value['trajectories'] = len(value['row'])
    value['ledger_sha256'] = _ledger_seal(value)
    return value


def fit_risk_priors(ledger):
    """One exact own-FIT statistical fit; no epsilon, clipping or NN construction."""
    _need(ledger['ledger_sha256'] == _ledger_seal(ledger)
          and 'parent_ledger_sha256' not in ledger
          and ledger['population_role'] == 'FIT'
          and np.array_equal(ledger['issue_rows'], np.arange(ledger['full_population_rows'], dtype=np.int64))
          and ledger['full_issue_ns_sha256'] == ledger['own_fit_issue_ns_sha256']
          and ledger['fold_upper_ns'] == ledger['level_fit_cutoff_ns'], 'EXACT_FULL_FIT_LEDGER')
    counts = np.zeros((5, 4, 4, 2), np.int64)
    for h in range(5):
        for q in range(4):
            for kind in range(3):
                take = (ledger['horizon'] == h) & (ledger['quantile'] == q) & (ledger['kind'] == kind)
                events = int((ledger['event_lead'][take] > 0).sum())
                risk = int(ledger['risk_cells'][take].sum())
                counts[h, q, kind, :] = (risk - events, events)
            take = ((ledger['horizon'] == h) & (ledger['quantile'] == q) & (ledger['kind'] == 2)
                    & (ledger['event_lead'] > 0) & (ledger['side'] >= 0))
            counts[h, q, 3] = (int((ledger['side'][take] == 0).sum()), int((ledger['side'][take] == 1).sum()))
    known = (counts > 0).all(axis=-1)
    probabilities = np.full((5, 4, 4), np.nan, np.float64)
    probabilities[known] = counts[..., 1][known] / counts.sum(axis=-1)[known]
    nullable = [[[float(p) if k else None for p, k in zip(probabilities[h, q], known[h, q])]
                 for q in range(4)] for h in range(5)]
    return dataset._seal({'schema_version': SCHEMA + '_fit_risk_priors', 'fold_id': ledger['fold_id'],
        'fit_cutoff_ns': ledger['fold_upper_ns'], 'fit_issue_ns_sha256': ledger['full_issue_ns_sha256'],
        'FIT_ledger_sha256': ledger['ledger_sha256'], 'fit_population_rows': ledger['full_population_rows'], 'levels_contract_sha256': ledger['levels_contract_sha256'],
        'timeframes': list(TF), 'wall_lead_slots': list(LEADS), 'head_kinds': list(KINDS),
        'negative_positive_counts': counts.tolist(), 'head_known': known.tolist(),
        'probabilities': nullable, 'probabilities_sha256': dataset.digest(probabilities),
        'head_known_sha256': dataset.digest(known), 'statistical_risk_prior_fit_populations': 1,
        'normalization_fits': 0, 'model_fits': 0, 'NN_forwards': 0,
        'unsupported_or_one_class': 'UNKNOWN_NO_FINITE_PRIOR', 'epsilon_used': False,
        'censoring_independence_proven': False})


def _stats(stats):
    _need(stats['schema_version'] == SCHEMA + '_fit_risk_priors'
          and stats['contract_sha256'] == dataset._seal(
              {k: v for k, v in stats.items() if k != 'contract_sha256'})['contract_sha256']
          and stats['timeframes'] == list(TF) and stats['head_kinds'] == list(KINDS)
          and stats['wall_lead_slots'] == list(LEADS), 'FROZEN_PRIOR_STATS')
    p = np.asarray(stats['probabilities'], np.float64); known = np.asarray(stats['head_known'])
    _need(p.shape == known.shape == (5, 4, 4) and known.dtype == np.bool_
          and np.isfinite(p[known]).all() and np.all((p[known] > 0) & (p[known] < 1))
          and np.isnan(p[~known]).all() and dataset.digest(p) == stats['probabilities_sha256']
          and dataset.digest(known) == stats['head_known_sha256'], 'FINITE_PRIOR_STATS')
    return p, known


def constant_prediction(issue_ns, stats):
    p, known = _stats(stats); prediction_clock(issue_ns)
    logits = np.full_like(p, np.nan)
    logits[known] = np.log(p[known]) - np.log1p(-p[known])
    return {'issue_ns': issue_ns.copy(), 'head_known': known.copy(),
        'logits_by_horizon': tuple(np.broadcast_to(logits[h][None, None],
                                  (len(issue_ns), k, 4, 4)).copy() for h, k in enumerate(LEADS)),
        'stats_sha256': stats['contract_sha256'], 'forecast_inputs': 'issue_clock_and_frozen_FIT_priors_only'}


def integrate_cdf(prediction):
    """Integrate only the declared weekly open calendar; never target observation masks."""
    issue = prediction['issue_ns']; clock = prediction_clock(issue)
    known = prediction['head_known']; _array(known, (5, 4, 4), np.bool_, 'HEAD_KNOWN_AXIS')
    result = []
    for h, k in enumerate(LEADS):
        value = prediction['logits_by_horizon'][h]
        z = value.detach().double().cpu().numpy() if isinstance(value, torch.Tensor) else value
        _array(z, (len(issue), k, 4, 4), np.float64, 'PREDICTION_LOGITS')
        valid = np.broadcast_to(known[h][None, None], z.shape)
        _need(np.isfinite(z[valid]).all() and np.isnan(z[~valid]).all(), 'PREDICTION_KNOWN_STORAGE')
        hazard = np.zeros_like(z)
        hazard[valid] = np.exp(-np.logaddexp(0., -z[valid]))
        open_bar = clock[:, :k, None]
        marginal = np.full((len(issue), k, 4, 2), np.nan, np.float64)
        for side in range(2):
            log_survival = np.cumsum(np.where(open_bar, -np.logaddexp(0., z[..., side]), 0.), axis=1)
            marginal[..., side] = np.where(known[h, :, side][None, None], -np.expm1(log_survival), np.nan)
        act_hazard = np.where(open_bar, hazard[..., 2], 0.)
        survival = np.cumprod(1. - act_hazard, axis=1)
        previous = np.concatenate((np.ones_like(survival[:, :1]), survival[:, :-1]), axis=1)
        act_mass = previous * act_hazard
        act_cdf = np.where(known[h, :, 2][None, None], 1. - survival, np.nan)
        direction_known = known[h, :, 2] & known[h, :, 3]
        up = np.cumsum(act_mass * hazard[..., 3], axis=1)
        down = np.cumsum(act_mass * (1. - hazard[..., 3]), axis=1)
        competing = np.where(direction_known[None, None, :, None], np.stack((up, down), axis=-1), np.nan)
        result.append({'marginal_UP_DOWN_CDF': marginal, 'competing_ACT_CDF': act_cdf,
                       'competing_UP_DOWN_CDF': competing,
                       'marginal_valid': known[h, :, :2].copy(), 'ACT_valid': known[h, :, 2].copy(),
                       'competing_direction_valid': direction_known.copy()})
    return {'issue_ns': issue.copy(), 'by_horizon': tuple(result), 'timeframes': TF,
            'calendar_owner': issue_path_contract()['closure_owner'],
            'target_future_availability_used': False, 'calibration_or_economic_edge_proven': False}


def trajectory_loss(prediction, ledger, stats):
    """Proper observed-prefix likelihood, mean per trajectory rather than risk cell."""
    _, known = _stats(stats)
    _need(ledger['ledger_sha256'] == _ledger_seal(ledger)
          and np.array_equal(prediction['issue_ns'], ledger['issue_ns'])
          and np.array_equal(prediction['head_known'], known)
          and prediction['stats_sha256'] == stats['contract_sha256']
          and ledger['levels_contract_sha256'] == stats['levels_contract_sha256']
          and ledger['fold_id'] == stats['fold_id'], 'LOSS_IDENTITY')
    clock = prediction_clock(ledger['issue_ns'])
    losses, supports = [], {}
    for h, k in enumerate(LEADS):
        z = prediction['logits_by_horizon'][h]
        _need(isinstance(z, torch.Tensor) and z.shape == (len(clock), k, 4, 4), 'LOSS_LOGIT_AXIS')
        for q in range(4):
            for kind in range(3):
                take = ((ledger['horizon'] == h) & (ledger['quantile'] == q) & (ledger['kind'] == kind))
                if not known[h, q, kind] or not take.any():
                    continue
                row = ledger['row'][take]; end = ledger['end_lead'][take]; event = ledger['event_lead'][take]
                mask = clock[row, :k] & (np.arange(1, k + 1)[None] <= end[:, None])
                _need(np.array_equal(mask.sum(axis=1), ledger['risk_cells'][take]), 'LOSS_RISK_PREFIX')
                row_t = torch.as_tensor(row, device=z.device)
                logits = z[row_t, :, q, kind]
                need_mask = torch.as_tensor(mask, device=z.device)
                _need(bool(torch.isfinite(logits[need_mask]).all()), 'FINITE_OBSERVED_HAZARD')
                safe_logits = torch.where(need_mask, logits, 0.)
                values = (F.softplus(safe_logits) * need_mask).sum(dim=1)
                event_ids = np.flatnonzero(event > 0)
                if len(event_ids):
                    at = torch.as_tensor(event_ids, device=z.device)
                    lead = torch.as_tensor(event[event_ids] - 1, device=z.device, dtype=torch.int64)
                    values = values.index_add(0, at, -logits[at, lead])
                if kind == 2 and known[h, q, 3]:
                    labels = ledger['side'][take]; side_ids = np.flatnonzero((event > 0) & (labels >= 0))
                    if len(side_ids):
                        at = torch.as_tensor(side_ids, device=z.device)
                        lead = torch.as_tensor(event[side_ids] - 1, device=z.device, dtype=torch.int64)
                        side_logits = z[row_t[at], lead, q, 3]
                        y = torch.as_tensor(labels[side_ids], device=z.device, dtype=z.dtype)
                        values = values.index_add(0, at, F.binary_cross_entropy_with_logits(side_logits, y, reduction='none'))
                losses.append(values)
                supports[f'{TF[h]}.q{q}.{TRAJECTORIES[kind]}'] = len(values)
    _need(bool(losses), 'UNKNOWN_NO_SUPPORTED_TRAJECTORY')
    values = torch.cat(losses)
    loss = values.mean()
    _need(bool(torch.isfinite(loss)), 'FINITE_TRAJECTORY_NLL')
    return loss, {'observed_trajectories': len(values), 'trajectory_NLL_sum': float(values.detach().double().sum()),
                  'supports': supports, 'reduction': 'trajectory_sum_then_mean', 'post_gap_risk_cells': 0,
                  'objective_scope': 'multitask composite, not full joint price-path likelihood',
                  'zero_SIDE_data_gradient_is_not_zero_AdamW_update_claim': True}


class _SurvivalTCN(nn.Module):
    def __init__(self, view_contract, stats, normalization_sha256):
        super().__init__()
        p, known = _stats(stats); width = matched.TCN['width']
        _need(known[..., :3].any(), 'UNKNOWN_NO_SUPPORTED_HAZARD_HEAD')
        self.kind = 'tcn'; self.view_contract = copy.deepcopy(view_contract); self.stats = copy.deepcopy(stats)
        self.normalization_sha256 = normalization_sha256; self.head_known = known.copy()
        self.proj = nn.Conv1d(view_contract['sequence_shape'][1], width, 1)
        self.convs = nn.ModuleList([nn.Conv1d(width, width, matched.TCN['kernel'], dilation=d) for d in matched.TCN['dilations']])
        self.norms = nn.ModuleList([nn.LayerNorm(width) for _ in self.convs])
        self.context = nn.Linear(width + view_contract['static_encoded_width'], width)
        self.lead = nn.Linear(1, width, bias=False)
        self.heads = nn.ModuleDict()
        for h, q, kind in np.argwhere(known):
            name = f'h{h}_q{q}_{KINDS[kind]}'
            head = nn.Linear(width, 1)
            with torch.no_grad():
                head.weight.zero_()
                head.bias.fill_(math.log(p[h, q, kind]) - math.log1p(-p[h, q, kind]))
            self.heads[name] = head

    def forward(self, sequence, static, flat):
        z = self.proj(sequence.transpose(1, 2))
        for conv, norm in zip(self.convs, self.norms):
            y = conv(z)
            z = z[:, :, -y.shape[-1]:] + F.gelu(norm(y.transpose(1, 2))).transpose(1, 2)
        context = self.context(torch.cat((_sequence_readout(z.transpose(1, 2)), static), dim=1))
        outputs = []
        for h, k in enumerate(LEADS):
            declared_lead = torch.arange(1, k + 1, device=z.device, dtype=z.dtype)[:, None] / k
            hidden = F.gelu(context[:, None] + self.lead(declared_lead)[None])
            quantiles = []
            for q in range(4):
                kinds = []
                for kind in KINDS:
                    name = f'h{h}_q{q}_{kind}'
                    kinds.append(self.heads[name](hidden).squeeze(-1) if name in self.heads else
                                 torch.full((len(sequence), k), float('nan'), device=z.device, dtype=z.dtype))
                quantiles.append(torch.stack(kinds, dim=-1))
            outputs.append(torch.stack(quantiles, dim=-2))
        return tuple(outputs)


def build_model(*, profile_binding, stats, normalization_sha256, device):
    _need(str(torch.__version__) == matched.TORCH_VERSION and device in ('cpu', 'cuda'), 'EXACT_TORCH_DEVICE')
    matched._digest(normalization_sha256); torch.manual_seed(matched.SEED)
    return _SurvivalTCN(matched.contract(profile_binding), stats, normalization_sha256).to(device)


def forward_model(model, view, issue_ns):
    """Prediction path has no target, gap, maturity, availability or ledger argument."""
    arrays = matched._view(view, model.view_contract, model.normalization_sha256)
    prediction_clock(issue_ns)
    _need(len(issue_ns) == len(arrays[0]) <= matched.BATCH_ROWS, 'BOUNDED_MATCHED_BATCH')
    device = next(model.parameters()).device
    inputs = tuple(torch.from_numpy(a.copy()).to(device) for a in arrays)
    return {'issue_ns': issue_ns.copy(), 'head_known': model.head_known.copy(),
        'stats_sha256': model.stats['contract_sha256'], 'logits_by_horizon': model(*inputs),
        'forecast_inputs': 'matched_issue_available_view_and_declared_wall_lead_only'}


def fixed_training_budget(issue_rows):
    _need(type(issue_rows) is int and issue_rows > 0, 'TRAIN_POPULATION_ROWS')
    batches = (issue_rows + matched.BATCH_ROWS - 1) // matched.BATCH_ROWS
    return {'passes': matched.PASSES, 'batch_rows': matched.BATCH_ROWS, 'batches_per_pass': batches,
            'actual_tail_rows': issue_rows - (batches - 1) * matched.BATCH_ROWS,
            'maximum_optimizer_updates': matched.PASSES * batches, 'order': 'chronological whole batches, same order each pass'}


def optimizer(model):
    return matched._optimizer(model)


def checkpoint(model, optimizer_state, *, cursor, curves):
    _need(type(cursor) is int and 0 <= cursor <= fixed_training_budget(model.stats['fit_population_rows'])['maximum_optimizer_updates']
          and all(p.grad is None for p in model.parameters()), 'CHECKPOINT_CURSOR_EMPTY_GRADS')
    return {'schema_version': SCHEMA + '_checkpoint', 'recipe': recipe(),
        'view_contract': copy.deepcopy(model.view_contract), 'stats': copy.deepcopy(model.stats),
        'normalization_sha256': model.normalization_sha256,
        'model': matched._cpu(model.state_dict()), 'optimizer': matched._cpu(optimizer_state.state_dict()),
        'optimizer_parameter_names': tuple(n for n, p in model.named_parameters() if p.requires_grad),
        'RNG': matched._rng(), 'cursor': cursor, 'curves': copy.deepcopy(curves), 'training': model.training}


def restore_checkpoint(value, *, profile_binding, stats, normalization_sha256, device):
    _need(value['schema_version'] == SCHEMA + '_checkpoint' and value['recipe'] == recipe()
          and value['stats'] == stats and value['view_contract'] == matched.contract(profile_binding)
          and value['normalization_sha256'] == normalization_sha256
          and type(value['cursor']) is int and 0 <= value['cursor'] <= fixed_training_budget(stats['fit_population_rows'])['maximum_optimizer_updates'],
          'EXACT_RESTORE_CONTRACT')
    model = build_model(profile_binding=profile_binding, stats=stats,
                        normalization_sha256=normalization_sha256, device=device)
    opt = optimizer(model)
    model.load_state_dict(value['model'], strict=True); opt.load_state_dict(value['optimizer'])
    _need(tuple(n for n, p in model.named_parameters() if p.requires_grad) == value['optimizer_parameter_names'],
          'RESTORED_OPTIMIZER_PARAMETERS')
    model.train(value['training']); opt.zero_grad(set_to_none=True); matched._restore_rng(value['RNG'])
    return model, opt
