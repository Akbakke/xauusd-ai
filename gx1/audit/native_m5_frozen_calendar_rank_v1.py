"""Month-conditioned frozen TRAIN price ranking; no IO, model, fit or launch.

The caller authenticates the original NPZ headers, full files, INITIAL, sources
and scope. Chunks are consumed synchronously, including their final EOF checks.
Only one month's two F32 score surfaces and int8 truth classes are retained.
"""
from __future__ import annotations

import re
import numpy as np

from gx1.contracts.native_m5_price_fact_targets_v1 import PRICE_FACT_HORIZONS
from gx1.audit.native_future_state_accuracy_bias_metrics_v1 import exact_auc

LEADS = tuple(PRICE_FACT_HORIZONS)
SCORES = ('net_price_up_logit', 'net_price_mean_bps')
TICK_NS = 300_000_000_000
MAX_SCORE_CHUNK_ROWS = 4096
MAX_ONE_MONTH_SCORE_BUFFER_BYTES = (
    31 * 24 * 60 // 5 * len(LEADS) * (2 * np.dtype(np.float32).itemsize + np.dtype(np.int8).itemsize)
)


def calendar_price_rank_arrays(*, prediction, price_truth, rows, calendar_months, fit_cutoff_ns):
    axes = ('issue_ns', 'source_rows')
    _need(all(len(values) == rows for values in (
        *(prediction[key] for key in (*axes, *SCORES)), *price_truth.values())), 'EXACT_ARRAY_ROWS')
    chunks = (
        {'prediction_axes': {key: prediction[key][take] for key in axes},
         'price_truth': {key: values[take] for key, values in price_truth.items()},
         'model_output': {key: prediction[key][take] for key in SCORES}}
        for take in (slice(left, left + MAX_SCORE_CHUNK_ROWS)
                     for left in range(0, rows, MAX_SCORE_CHUNK_ROWS)))
    return calendar_price_rank_score(chunks=chunks, rows=rows, calendar_months=calendar_months,
        fit_cutoff_ns=fit_cutoff_ns, max_score_buffer_bytes=MAX_ONE_MONTH_SCORE_BUFFER_BYTES)


def _need(ok, reason):
    if not bool(ok):
        raise ValueError('FROZEN_CALENDAR_RANK_' + reason)


def calendar_price_rank_score(*, chunks, rows, calendar_months, fit_cutoff_ns,
                              max_score_buffer_bytes):
    """Exact per-month/per-lead AUC on known nonzero price outcomes.

    All declared months and all 288 leads are reported, including empty and
    single-class support. Within-month pair-weighted AUC compares only pairs in
    the same month. It is not pooled global AUC or independent-sample inference.
    Explicit caller budgets bound numeric score buffers, not RSS or file cache.
    """
    _need(type(rows) is int and rows > 0, 'ROWS')
    _need(type(fit_cutoff_ns) is int and fit_cutoff_ns > 0
          and fit_cutoff_ns % TICK_NS == 0, 'FIT_CUTOFF')
    _need(isinstance(calendar_months, (list, tuple)) and calendar_months
          and all(type(m) is str and re.fullmatch(r'\d{4}-\d{2}', m)
                  for m in calendar_months)
          and list(calendar_months) == sorted(set(calendar_months)), 'MONTHS')
    _need(LEADS == tuple(range(5, 1441, 5)), 'FULL_288_LEADS')
    capacities = {}
    for month in calendar_months:
        start = np.datetime64(month, 'M')
        _need(str(start) == month, 'CANONICAL_MONTH')
        duration = (start + np.timedelta64(1, 'M')).astype('datetime64[ns]') - start.astype('datetime64[ns]')
        capacities[month] = int(duration / np.timedelta64(TICK_NS, 'ns'))
    capacity = min(rows, max(capacities.values()))
    planned_bytes = capacity * len(LEADS) * (4 + 4 + 1)
    _need(type(max_score_buffer_bytes) is int and 0 < planned_bytes <= max_score_buffer_bytes,
          'SCORE_BUFFER_BUDGET')
    score_up = score_mean = classes = None
    reports = {}
    seen = used = 0
    previous_issue = previous_source = None
    current_month = None
    peak_month_rows = 0
    totals = np.zeros((len(LEADS), 3), np.int64)
    horizons_ns = np.asarray(LEADS, np.int64) * 60_000_000_000

    def finish_month(month, count):
        nonlocal peak_month_rows
        per_lead = {}
        peak_month_rows = max(peak_month_rows, count)
        for q, h in enumerate(LEADS):
            label = classes[:count, q]
            counts = [int((label == j).sum()) for j in range(3)]
            totals[q] += counts
            selected = (label == 0) | (label == 2)
            positive = label[selected] == 2
            both = counts[0] > 0 and counts[2] > 0
            scores = {}
            for key, buffer in zip(SCORES, (score_up, score_mean)):
                values = buffer[:count, q][selected]
                auc = exact_auc(values, positive)
                _need((auc is None) is (not both), 'AUC_SUPPORT')
                f64 = values.astype(np.float64)
                scores[key] = {
                    'AUC': auc,
                    'known_nonzero_mean': float(f64.mean()) if len(f64) else None,
                    'known_nonzero_std': float(f64.std()) if len(f64) else None,
                    'known_nonzero_minimum': float(f64.min()) if len(f64) else None,
                    'known_nonzero_maximum': float(f64.max()) if len(f64) else None,
                }
            known = sum(counts)
            per_lead[str(h)] = {
                'known_count': known, 'unknown_count': count - known,
                'class_counts_DOWN_EXACT_ZERO_UP': counts,
                'known_nonzero_count': counts[0] + counts[2],
                'within_month_positive_negative_pairs': counts[0] * counts[2],
                'constant_reference_AUC': .5 if both else None,
                'AUC_status': ('KNOWN_BOTH_CLASSES' if both else 'UNKNOWN_SINGLE_CLASS'
                               if counts[0] + counts[2] else 'UNKNOWN_NO_NONZERO_SUPPORT'),
                'scores': scores,
            }
        reports[month] = {'rows': count, 'per_lead': per_lead}

    try:
        score_up = np.empty((capacity, len(LEADS)), np.float32)
        score_mean = np.empty_like(score_up)
        classes = np.empty((capacity, len(LEADS)), np.int8)
        _need(score_up.nbytes + score_mean.nbytes + classes.nbytes == planned_bytes,
              'EXACT_BUFFER_NBYTES')
        for packet in chunks:
            model, truth = packet['model_output'], packet['price_truth']
            issue, source = truth['issue_ns'], truth['source_rows']
            n = len(issue)
            _need(0 < n <= MAX_SCORE_CHUNK_ROWS and issue.dtype == source.dtype == np.int64
                  and issue.shape == source.shape == (n,)
                  and np.all(issue > 0) and np.all(issue % TICK_NS == 0)
                  and np.all(issue < fit_cutoff_ns)
                  and np.all(source >= 0) and np.all(np.diff(issue) > 0)
                  and np.all(np.diff(source) > 0)
                  and (previous_issue is None or int(issue[0]) > previous_issue)
                  and (previous_source is None or int(source[0]) > previous_source), 'AXES')
            axes = packet['prediction_axes']
            _need(all(axes[key].dtype == np.int64 and axes[key].shape == (n,)
                      and np.array_equal(axes[key], truth[key])
                      for key in ('issue_ns', 'source_rows')), 'PREDICTION_TRUTH_AXES')
            y, known = truth['net_change_bps'], truth['net_price_known']
            _need(y.dtype == np.float64 and known.dtype == np.bool_
                  and y.shape == known.shape == (n, len(LEADS))
                  and np.isfinite(y[known]).all() and np.isnan(y[~known]).all(), 'PRICE_TRUTH')
            _need(not np.any(known & (issue[:, None] >= fit_cutoff_ns - horizons_ns)),
                  'MATURE_KNOWN_SUPPORT')
            _need(all(model[key].dtype == np.float32
                      and model[key].shape == (n, len(LEADS))
                      and np.isfinite(model[key]).all() for key in SCORES), 'RAW_F32_SCORES')
            months = issue.astype('datetime64[ns]').astype('datetime64[M]').astype(str)
            _need(all(month in capacities for month in months), 'DECLARED_MONTHS')
            boundaries = np.r_[0, np.flatnonzero(months[1:] != months[:-1]) + 1, n]
            for start, stop in zip(boundaries[:-1], boundaries[1:]):
                month = str(months[start])
                if current_month != month:
                    if current_month is not None:
                        finish_month(current_month, used)
                    current_month, used = month, 0
                take = int(stop - start)
                _need(used + take <= min(capacity, capacities[month]), 'MONTH_ROW_BOUND')
                score_up[used:used + take] = model[SCORES[0]][start:stop]
                score_mean[used:used + take] = model[SCORES[1]][start:stop]
                label = classes[used:used + take]
                label.fill(-1)
                k, target = known[start:stop], y[start:stop]
                label[k & (target < 0)] = 0
                label[k & (target == 0)] = 1
                label[k & (target > 0)] = 2
                _need(np.array_equal(label >= 0, k), 'EXACT_KNOWN_PARTITION')
                used += take
            seen += n
            _need(seen <= rows, 'EXACT_ROW_BOUND')
            previous_issue, previous_source = int(issue[-1]), int(source[-1])
        _need(seen == rows, 'EXHAUSTED_EXACT_ROWS')
        if current_month is not None:
            finish_month(current_month, used)
        for month in calendar_months:
            if month not in reports:
                finish_month(month, 0)
        reports = {month: reports[month] for month in calendar_months}
        summaries = {}
        for h in LEADS:
            cells = [reports[m]['per_lead'][str(h)] for m in calendar_months]
            valid = [c for c in cells if c['within_month_positive_negative_pairs']]
            pairs = sum(c['within_month_positive_negative_pairs'] for c in valid)
            summaries[str(h)] = {
                'both_classes_month_count': len(valid),
                'unknown_or_single_class_month_count': len(cells) - len(valid),
                'within_month_positive_negative_pairs': pairs,
                'scores': {key: {
                    'equal_valid_month_AUC': sum(c['scores'][key]['AUC'] for c in valid) / len(valid) if valid else None,
                    'within_month_pair_weighted_AUC': sum(c['scores'][key]['AUC'] * c['within_month_positive_negative_pairs'] for c in valid) / pairs if pairs else None,
                } for key in SCORES},
            }
        return {
            'schema_version': 'gx1_frozen_TRAIN_month_conditioned_price_rank_v1',
            'rows': seen, 'query_minutes': list(LEADS), 'calendar_months': reports,
            'per_lead_within_month_summary': summaries,
            'per_lead_class_counts_DOWN_EXACT_ZERO_UP': totals.tolist(),
            'class_counts_summed_over288': totals.sum(axis=0).tolist(),
            'allocated_score_buffer_bytes': planned_bytes, 'maximum_buffer_month_rows': capacity,
            'actual_maximum_month_rows': peak_month_rows,
            'limits': [
                'Caller authenticates original immutable files, header inventory, axes and scope; iterator must complete SHA/CRC checks.',
                'AUC excludes EXACT_ZERO and UNKNOWN; all 288 leads and declared months retained.',
                'Within-month pairs only; equal-month summary excludes and counts unsupported months. Neither is global pooled AUC.',
                'No independent-sample significance, calibration, fitting, threshold, horizon winner, generalization or economic-edge claim.',
                'Score buffer bytes exclude report objects, caller row buffers, RSS and filesystem cache; actual resources remain caller-measured.',
            ],
            'model_fits': 0, 'NN_forwards': 0, 'TEST_used': False,
            'generalization_or_economic_edge_qualified': False,
        }
    finally:
        closer = getattr(chunks, 'close', None)
        if closer is not None:
            closer()
        score_up = score_mean = classes = None
