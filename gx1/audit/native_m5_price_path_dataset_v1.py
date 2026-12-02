"""Full-population native M5 issue-path targets; no model, feature copy or launch.

The caller owns admission and physical source/input bookends. This producer
authenticates the eight original issue axes and keeps feature-dataset positions
separate from native price-tape positions. Every publication is no-replace.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import pandas as pd

from gx1.audit.native_m5_price_path_research_v1 import digest, need, publish_json, read, ref
from gx1.contracts.market_state_native_m5_targets_v1 import TICK_NS, TIMEFRAMES, issue_path_contract

SCHEMA = 'gx1_native_m5_price_path_dataset_v1'
CUTOFF_NS = 1767225600000000000  # 2026-01-01, no 2026 or TEST target observation.
FOLDS = ('F1', 'F2', 'F3', 'F4')
SIDES = ('UP', 'DOWN')
LEVEL_UNSUPPORTED_CENSOR_CODE = 7
GENERIC_ARRAYS = ('regression', 'regression_mask', 'regression_available_ns',
                  'event', 'event_mask', 'event_available_ns', 'issue_ns')


def _seal(value, field='contract_sha256'):
    from hashlib import sha256
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return {**value, field: sha256(raw).hexdigest()}


def _phase(name, **details):
    print(json.dumps({'phase': name, **details}, sort_keys=True, allow_nan=False), flush=True)


def _headers(arrays):
    return {key: {'shape': list(value.shape), 'dtype': value.dtype.str, 'sha256': digest(value)}
            for key, value in arrays.items()}


def _publish_npz(root, name, arrays):
    from gx1.contracts.immutable_event_authority_v1 import _publish_file_noreplace, _fsync_directory
    root = Path(root)
    fd, temporary = tempfile.mkstemp(prefix='.' + name + '.', dir=root)
    staging = Path(temporary)
    try:
        with os.fdopen(fd, 'wb') as stream:
            np.savez(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        _publish_file_noreplace(staging, root / name)
        _fsync_directory(root)
    finally:
        staging.unlink(missing_ok=True)
    return ref(root / name)


def _axes(plan):
    """Read only the certified axes, not feature matrices or old state labels."""
    source = read(plan['inputs']['state_dataset'])
    need(source['cutoff_ns'] == CUTOFF_NS
         and source['native_manifest'] == plan['inputs']['native_manifest']
         and source['raw_target_tape'] == plan['inputs']['raw_tape'], 'DATASET_SOURCE')
    axes, manifests = {}, {}
    for fold in FOLDS:
        manifest = read(plan['inputs'][fold + '_manifest'])
        need(manifest['fold_id'] == fold and manifest['source_dataset'] == plan['inputs']['state_dataset']
             and manifest['TEST_rows'] == 0, 'ORIGINAL_FOLD')
        manifests[fold] = manifest
        for population in ('fit', 'score'):
            descriptor = manifest[population]
            binding = plan['inputs'][fold + '_' + population + '_arrays']
            cert_ref = plan['inputs'][fold + '_' + population + '_certificate']
            certificate = read(cert_ref)
            need(binding == descriptor['arrays'] and cert_ref == descriptor['certificate']
                 and certificate['arrays'] == binding and ref(binding['path']) == binding
                 and certificate['fold_id'] == fold
                 and certificate['population_role'] == population.upper()
                 and certificate['source_dataset'] == manifest['source_dataset']
                 and certificate['source_snapshot'] == manifest['source_snapshot'], 'ORIGINAL_CERTIFICATE')
            for key in ('rows', 'lower_ns', 'upper_ns', 'issue_ns_sha256', 'source_rows_sha256'):
                need(certificate[key] == descriptor[key], 'ORIGINAL_CERTIFICATE_' + key)
            with np.load(binding['path'], allow_pickle=False) as archive:
                issues, rows = archive['issue_ns'], archive['source_rows']
            need(issues.dtype == rows.dtype == np.int64 and issues.ndim == rows.ndim == 1
                 and len(issues) == len(rows) == descriptor['rows'] and len(issues) > 0
                 and np.all(np.diff(issues) > 0) and np.all(np.diff(rows) > 0) and rows[0] >= 0
                 and digest(issues) == descriptor['issue_ns_sha256']
                 and digest(rows) == descriptor['source_rows_sha256']
                 and 0 < descriptor['lower_ns'] <= int(issues[0])
                 and int(issues[-1]) < descriptor['upper_ns'] <= CUTOFF_NS
                 and np.all(issues % TICK_NS == 0), 'ORIGINAL_AXES')
            axes[fold + '_' + population] = {'issue_ns': issues, 'source_rows': rows,
                'descriptor': descriptor, 'arrays': binding, 'certificate': cert_ref}
        need(manifest['fit']['upper_ns'] == manifest['score']['lower_ns'], 'FOLD_CHRONOLOGY')
    union = np.unique(np.concatenate([v['issue_ns'] for v in axes.values()]))
    header = source['array_headers']['issue_ns']
    need(header['dtype'] == np.dtype(np.int64).str and header['shape'] == [len(union)]
         and header['sha256'] == digest(union) == source['TRAIN_issue_ns_sha256'],
         'CANONICAL_TRAIN_UNION')
    if 'expected_union_rows' in plan:
        need(type(plan['expected_union_rows']) is int and len(union) == plan['expected_union_rows'], 'EXPECTED_UNION_ROWS')
    if 'expected_union_issue_ns_sha256' in plan:
        need(digest(union) == plan['expected_union_issue_ns_sha256'], 'EXPECTED_UNION_ISSUE_SHA')
    canonical_rows = np.full(len(union), -1, np.int64)
    for value in axes.values():
        at = np.searchsorted(union, value['issue_ns'])
        old = canonical_rows[at]
        need(np.all((old < 0) | (old == value['source_rows'])), 'SAME_FEATURE_SOURCE_JOIN')
        canonical_rows[at] = value['source_rows']
        value['union_rows'] = at
    need(np.all(canonical_rows >= 0) and np.all(np.diff(canonical_rows) > 0), 'CANONICAL_FEATURE_ROWS')
    return source, manifests, axes, union, canonical_rows


def _clock(tape, union):
    """One shared expected open clock for exact own-cutoff partial observations."""
    from gx1.contracts.xau_tape_provenance_v1 import scheduled_weekly_closure_mask
    horizon = max(issue_path_contract()['horizon_minutes']) * 60_000_000_000
    last = min(int(union[-1]) + horizon, CUTOFF_NS - TICK_NS)
    grid = np.arange(int(union[0]), last, TICK_NS, dtype=np.int64)
    expected = grid[~scheduled_weekly_closure_mask(pd.to_datetime(grid, utc=True))]
    starts = tape.issue_ns - TICK_NS
    at = np.searchsorted(starts, expected)
    present = at < len(starts)
    ids = np.flatnonzero(present)
    present[ids] &= starts[at[ids]] == expected[ids]
    return expected, expected[~present]


def project_raw(raw, rows, *, cutoff_ns, tape, clock):
    """Mask global facts at an earlier own fold cutoff without future-value reuse."""
    n = len(raw['issue_ns'])
    need(type(cutoff_ns) is int and 0 < cutoff_ns <= CUTOFF_NS, 'PROJECTION_CUTOFF')
    out = {key: value[rows].copy() if key != 'horizon_minutes' and value.ndim and len(value) == n else value.copy()
           for key, value in raw.items() if isinstance(value, np.ndarray)}
    issue, endpoint = out['issue_ns'], out['endpoint_ns']
    need(np.all(issue < cutoff_ns), 'PROJECTION_ISSUES')
    mature = endpoint < cutoff_ns
    terminal = out['terminal_observed'] & mature
    path = out['path_observed'] & mature
    out.update(path_mature=mature, terminal_observed=terminal, path_observed=path)
    until = np.minimum(endpoint, cutoff_ns - TICK_NS)
    expected, missing = clock
    out['expected_open_bars'] = (np.searchsorted(expected, until) -
                                np.searchsorted(expected, issue)[:, None]).astype(np.int64)
    out['missing_open_bars'] = (np.searchsorted(missing, until) -
                               np.searchsorted(missing, issue)[:, None]).astype(np.int64)
    out['observed_bars'] = (np.searchsorted(tape.issue_ns, until, side='right') -
                           np.searchsorted(tape.issue_ns, issue, side='right')[:, None]).astype(np.int64)
    need(np.array_equal(out['observed_bars'], out['expected_open_bars'] - out['missing_open_bars']),
         'PROJECTED_SOURCE_CLOCK')
    out['observed_path_nonempty'] = out['observed_bars'] > 0
    gap = out['first_missing_open_ns']
    gap[(gap < issue[:, None]) | (gap >= until)] = -1
    out['prefix_observed_until_ns'] = np.where(gap >= 0, gap, until)
    out['terminal_censor_reason'] = np.where(terminal, 0, np.where(~mature, 1, 4)).astype(np.int8)
    out['path_censor_reason'] = np.where(path, 0, np.where(~mature, 1,
                                      np.where(out['missing_open_bars'] > 0, 2, 3))).astype(np.int8)
    for key in ('terminal_move_price', 'terminal_move_bps', 'terminal_move_atr'):
        mask = terminal & (out['scale_known'] if key.endswith('_atr') else True)
        out[key][~mask] = np.nan
    for base in ('mfe', 'pre_mfe_mae_lower', 'pre_mfe_mae_upper'):
        for unit in ('price', 'bps', 'atr'):
            mask = path & (out['scale_known'] if unit == 'atr' else True)
            out[base + '_' + unit][~np.broadcast_to(mask[..., None], out[base + '_' + unit].shape)] = np.nan
    # A partial bound measured after an earlier cutoff is not an own-fold fact.
    out['observed_mfe_lower_bound_price'][~np.broadcast_to(mature[..., None],
                                                        out['observed_mfe_lower_bound_price'].shape)] = np.nan
    for key in ('peak_bar_start_ns', 'peak_available_ns', 'peak_source_row', 'extrema_order_code'):
        out[key][~np.broadcast_to(path[..., None], out[key].shape)] = -1
    return out


def fit_levels(fit, *, fold_id, source_ref, original_population):
    """Positive-excursion size convention; keep every nonpositive/unknown row in counts."""
    known = fit['path_observed'] & fit['scale_known']
    values = fit['mfe_atr']
    levels = np.full((5, 2, 4), np.nan, np.float64)
    level_known = np.zeros(levels.shape, np.bool_)
    support = {}
    for j, tf in enumerate(TIMEFRAMES):
        support[tf] = {}
        for side, name in enumerate(SIDES):
            mask = known[:, j] & np.isfinite(values[:, j, side])
            y = values[:, j, side][mask]
            positive = y[y > 0]
            status = 'UNKNOWN_NO_POSITIVE_FIT_EXCURSION'
            if len(positive):
                q = np.quantile(positive, [.25, .5, .75, .9], method='linear')
                if np.isfinite(q).all() and np.all(q > 0) and np.all(np.diff(q) >= 0):
                    levels[j, side] = q
                    level_known[j, side] = True
                    status = 'OBSERVED_POSITIVE_FIT_QUANTILES'
                else:
                    status = 'UNKNOWN_DEGENERATE_FIT_LEVELS'
            support[tf][name] = {'total_rows': len(values), 'observed_ATR_rows': len(y),
                'positive': int((y > 0).sum()), 'zero': int((y == 0).sum()), 'negative': int((y < 0).sum()),
                'unknown': int(len(values) - len(y)), 'status': status}
    serial = [[[float(v) if k else None for v, k in zip(levels[j, s], level_known[j, s])]
               for s in range(2)] for j in range(5)]
    value = _seal({'schema_version': SCHEMA + '_fit_levels', 'fold_id': fold_id,
        'target_contract_sha256': issue_path_contract()['contract_sha256'],
        'native_source_ref': dict(source_ref), 'fit_cutoff_ns': original_population['upper_ns'],
        'fit_issue_ns_sha256': digest(fit['issue_ns']), 'fit_source_rows_sha256': original_population['source_rows_sha256'],
        'original_population': original_population, 'timeframes': list(TIMEFRAMES), 'side_order': list(SIDES),
        'level_names': ['q25', 'q50', 'q75', 'q90'], 'quantiles': [.25, .5, .75, .9],
        'quantile_method': 'numpy.linear', 'domain': 'strictly_positive_mfe_atr',
        'nonpositive_rows_retained_as_negative_event_examples': True,
        'levels_atr': serial, 'level_known': level_known.tolist(), 'support': support,
        'levels_array_sha256': digest(levels), 'level_known_sha256': digest(level_known),
        'normalization_fit': False, 'prior_fit': False, 'model_fit': False, 'score_labels_used': False})
    return value, levels, level_known


def project_events(path, tape, levels, level_known):
    """Event facts only; no continuous regather or fitted statistic."""
    n = len(path['issue_ns']); shape = (n, 5, 2, 4)
    out = {key: np.zeros(shape, np.bool_) for key in ('hit', 'hit_known', 'first_hit_bar_known')}
    for key in ('first_hit_interval_lower_ns', 'first_hit_interval_upper_ns',
                'first_observed_hit_source_row', 'right_censor_ns', 'event_available_ns'):
        out[key] = np.full(shape, -1, np.int64)
    out['censor_reason'] = np.full(shape, LEVEL_UNSUPPORTED_CENSOR_CODE, np.int8)
    out['opposite_hit_order_code'] = np.full((n, 5, 4), -1, np.int8)
    starts = tape.issue_ns - TICK_NS
    for i, issue in enumerate(path['issue_ns']):
        lo = int(np.searchsorted(tape.issue_ns, issue, side='right'))
        for j in range(5):
            gap = int(path['first_missing_open_ns'][i, j])
            until = int(path['prefix_observed_until_ns'][i, j])
            # A gap censors first-time certainty, but later observed prices can prove a hit.
            observed_until = int(path['endpoint_ns'][i, j]) if path['path_mature'][i, j] else int(path['_cutoff_ns']) - TICK_NS
            hi = int(np.searchsorted(tape.issue_ns, observed_until, side='right'))
            full = bool(path['path_observed'][i, j])
            nonempty = hi > lo
            for side in range(2):
                valid = level_known[j, side]
                if not valid.any():
                    continue
                out['right_censor_ns'][i, j, side, valid] = until
                if not path['scale_known'][i, j]:
                    out['censor_reason'][i, j, side, valid] = 6
                    continue
                if not nonempty:
                    out['censor_reason'][i, j, side, valid] = 4 if not path['path_mature'][i, j] else 5
                    continue
                favorable = (tape.ohlc[lo:hi, 1] - path['reference_price'][i] if side == 0
                             else path['reference_price'][i] - tape.ohlc[lo:hi, 2])
                for k in np.flatnonzero(valid):
                    barrier = float(levels[j, side, k] * path['atr_asof'][i, j])
                    need(np.isfinite(barrier) and barrier > 0, 'EVENT_PRICE_LEVEL')
                    hits = np.flatnonzero(favorable >= barrier)
                    if len(hits):
                        row = lo + int(hits[0]); first_known = gap < 0 or gap >= int(starts[row])
                        out['hit'][i, j, side, k] = out['hit_known'][i, j, side, k] = True
                        out['first_hit_bar_known'][i, j, side, k] = first_known
                        out['first_hit_interval_lower_ns'][i, j, side, k] = int(starts[row]) if first_known else gap
                        out['first_hit_interval_upper_ns'][i, j, side, k] = int(tape.issue_ns[row])
                        out['first_observed_hit_source_row'][i, j, side, k] = int(tape.source_row[row])
                        out['event_available_ns'][i, j, side, k] = int(tape.issue_ns[row])
                        out['right_censor_ns'][i, j, side, k] = -1
                        out['censor_reason'][i, j, side, k] = 0 if first_known else 1
                    elif full:
                        out['hit_known'][i, j, side, k] = True
                        out['event_available_ns'][i, j, side, k] = int(path['endpoint_ns'][i, j])
                        out['censor_reason'][i, j, side, k] = 2
                    else:
                        out['censor_reason'][i, j, side, k] = 3 if gap >= 0 else 4 if not path['path_mature'][i, j] else 5
            for k in range(4):
                known = out['hit_known'][i, j, :, k]; hit = out['hit'][i, j, :, k]
                if not known.all():
                    continue
                if not hit.any(): code = 0
                elif not hit[1]: code = 4
                elif not hit[0]: code = 5
                elif out['first_hit_bar_known'][i, j, :, k].all():
                    h = out['first_observed_hit_source_row'][i, j, :, k]
                    code = 3 if h[0] == h[1] else 1 if h[0] < h[1] else 2
                else: code = -1
                out['opposite_hit_order_code'][i, j, k] = code
    return out


def model_schema(fold_id, levels_ref):
    regression, event = [], []
    for j, tf in enumerate(TIMEFRAMES):
        regression.append({'name': 'terminal.' + tf + '.ATR', 'field': 'terminal_move_atr',
                           'index': [j], 'mask': 'terminal_observed&scale_known', 'unit': 'issue_causal_TF_ATR'})
        for side, name in enumerate(SIDES):
            for field in ('mfe', 'pre_mfe_mae_lower', 'pre_mfe_mae_upper'):
                regression.append({'name': field + '.' + tf + '.' + name + '.ATR', 'field': field + '_atr',
                                   'index': [j, side], 'mask': 'path_observed&scale_known', 'unit': 'issue_causal_TF_ATR'})
            for k, level in enumerate(('q25', 'q50', 'q75', 'q90')):
                event.append({'name': 'hit.' + tf + '.' + name + '.' + level, 'field': 'hit',
                              'index': [j, side, k], 'mask': 'hit_known', 'unit': 'boolean_occurrence'})
    return _seal({'schema_version': SCHEMA + '_model_schema', 'fold_id': fold_id, 'levels': levels_ref,
        'base_target_contract_sha256': issue_path_contract()['contract_sha256'],
        'regression': regression, 'event': event, 'regression_names': [v['name'] for v in regression],
        'event_names': [v['name'] for v in event], 'timeframes': list(TIMEFRAMES), 'side_order': list(SIDES),
        'availability': 'continuous_and_known_negative_at_endpoint_positive_at_observed_first_hit_close',
        'unknown_float': 'NaN_with_false_mask', 'unknown_boolean_payload': 'false_is_not_known_negative',
        'unsupported_heads_retained': True, 'model_input': False})


def _generic(path, events, schema):
    regression, masks, available = [], [], []
    for coordinate in schema['regression']:
        at = tuple([slice(None)] + coordinate['index'])
        value = path[coordinate['field']][at]
        j = coordinate['index'][0]
        mask = ((path['terminal_observed'] if coordinate['field'] == 'terminal_move_atr' else path['path_observed'])[:, j]
                & path['scale_known'][:, j] & np.isfinite(value))
        regression.append(np.where(mask, value, np.nan)); masks.append(mask)
        available.append(np.where(mask, path['endpoint_ns'][:, j], -1))
    return {'regression': np.stack(regression, axis=1).astype(np.float64),
        'regression_mask': np.stack(masks, axis=1), 'regression_available_ns': np.stack(available, axis=1),
        'event': events['hit'].reshape(len(path['issue_ns']), -1).copy(),
        'event_mask': events['hit_known'].reshape(len(path['issue_ns']), -1).copy(),
        'event_available_ns': events['event_available_ns'].reshape(len(path['issue_ns']), -1).copy(),
        'issue_ns': path['issue_ns'].copy()}


def _sign_counts(values, mask):
    y = values[mask & np.isfinite(values)]
    return {'positive': int((y > 0).sum()), 'zero': int((y == 0).sum()), 'negative': int((y < 0).sum()),
            'observed': len(y), 'unknown': int(len(values) - len(y))}


def coverage(path, events=None):
    dates = pd.to_datetime(path['issue_ns'], utc=True)
    def panel(select):
        result = {}
        for j, tf in enumerate(TIMEFRAMES):
            result[tf] = {'issue_rows': int(select.sum()),
                **{key: int(path[key][select, j].sum()) for key in
                   ('terminal_observed', 'path_observed', 'path_mature', 'scale_known', 'scale_degenerate', 'observed_path_nonempty')},
                'missing_open_bars': int(path['missing_open_bars'][select, j].sum()),
                'terminal_unknown': int((~path['terminal_observed'][select, j]).sum()),
                'full_path_unknown': int((~path['path_observed'][select, j]).sum()),
                'terminal_ATR_usable': int((path['terminal_observed'][select, j] & path['scale_known'][select, j]).sum()),
                'full_path_ATR_usable': int((path['path_observed'][select, j] & path['scale_known'][select, j]).sum()),
                'terminal_censor_reasons': {str(code): int((path['terminal_censor_reason'][select, j] == code).sum()) for code in range(6)},
                'path_censor_reasons': {str(code): int((path['path_censor_reason'][select, j] == code).sum()) for code in range(6)},
                'signed_MFE': {side: {
                    'price': _sign_counts(path['mfe_price'][select, j, s], path['path_observed'][select, j]),
                    'ATR': _sign_counts(path['mfe_atr'][select, j, s], path['path_observed'][select, j] & path['scale_known'][select, j])}
                    for s, side in enumerate(SIDES)}}
            if events is not None:
                result[tf]['events'] = {side: {level: {
                    'known': int(events['hit_known'][select, j, s, k].sum()),
                    'positive': int(events['hit'][select, j, s, k].sum()),
                    'negative': int((events['hit_known'][select, j, s, k] & ~events['hit'][select, j, s, k]).sum()),
                    'unknown': int((~events['hit_known'][select, j, s, k]).sum()),
                    'first_hit_bar_known': int(events['first_hit_bar_known'][select, j, s, k].sum())}
                    for k, level in enumerate(('q25', 'q50', 'q75', 'q90'))} for s, side in enumerate(SIDES)}
        return result
    all_rows = np.ones(len(dates), np.bool_)
    return {'whole_population': panel(all_rows),
            'calendar': {name: {str(int(value)): panel(np.asarray(axis == value))
                               for value in np.unique(axis)}
                         for name, axis in (('weekday_UTC_Monday0', dates.weekday),
                                            ('month_UTC', dates.month), ('year_UTC', dates.year))}}


def model_targets(arrays, schema):
    """Pure generic packet validation; no IO, feature loading or model import."""
    need(schema == model_schema(schema['fold_id'], schema['levels']), 'MODEL_SCHEMA')
    issue = arrays['issue_ns']; n = len(issue)
    need(issue.dtype == np.int64 and issue.ndim == 1 and n > 0 and np.all(np.diff(issue) > 0)
         and np.all(issue % TICK_NS == 0) and np.all(issue < CUTOFF_NS), 'GENERIC_ISSUE_AXIS')
    result = {key: arrays[key] for key in GENERIC_ARRAYS}
    for group, names in (('regression', schema['regression_names']), ('event', schema['event_names'])):
        y, mask, available = (result[group + suffix] for suffix in ('', '_mask', '_available_ns'))
        need(y.shape == mask.shape == available.shape == (n, len(names))
             and mask.dtype == np.bool_ and available.dtype == np.int64
             and (y.dtype == np.float64 if group == 'regression' else y.dtype == np.bool_),
             'GENERIC_SHAPE_' + group)
        need(np.all(available[mask] > np.broadcast_to(issue[:, None], y.shape)[mask])
             and np.all(available[mask] < CUTOFF_NS) and np.all(available[~mask] == -1),
             'GENERIC_AVAILABILITY_' + group)
        need(np.isfinite(y[mask]).all() and np.isnan(y[~mask]).all() if group == 'regression'
             else not y[~mask].any(), 'GENERIC_UNKNOWN_' + group)
    return {**result, 'regression_names': tuple(schema['regression_names']),
            'event_names': tuple(schema['event_names']), 'target_contract_sha256': schema['contract_sha256']}


def load_model_targets(certificate_ref):
    """Authenticated generic model API; no feature loading, fit or head deletion."""
    certificate = read(certificate_ref); schema = read(certificate['model_schema'])
    binding = certificate['arrays']
    need(ref(binding['path']) == binding, 'MODEL_TARGET_BYTES')
    with np.load(binding['path'], allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in GENERIC_ARRAYS}
        source_rows = archive['source_rows']
    need(digest(arrays['issue_ns']) == certificate['issue_ns_sha256']
         and digest(source_rows) == certificate['source_rows_sha256']
         and len(arrays['issue_ns']) == certificate['rows'], 'MODEL_SOURCE_JOIN')
    for key, value in arrays.items():
        need(_headers({key: value})[key] == certificate['array_headers'][key], 'MODEL_HEADER_' + key)
    return model_targets(arrays, schema)


def _check_root(root):
    root = Path(root)
    need(root.is_absolute() and root.is_dir() and root.resolve() == root and not root.is_symlink(), 'OUTPUT_ROOT')
    return root


def _fresh(root, names):
    need(not any((root / name).exists() for name in names), 'FRESH_DATASET_OUTPUTS')


def _validate_contract(plan, tape=None):
    need(plan['target_contract'] == issue_path_contract()
         and plan.get('cutoff_ns', CUTOFF_NS) == CUTOFF_NS, 'FULL_TARGET_CONTRACT')
    if tape is not None:
        need(dict(tape.source_ref) == plan['inputs']['native_manifest']
             and tape.cutoff_ns >= CUTOFF_NS, 'FULL_TAPE_SOURCE')


def _common_report(stage, union, source_rows, started):
    return {'schema_version': SCHEMA, 'materialization_stage': stage,
        'evidence_class': 'MEASURED_GENUINE_NATIVE_M5', 'rows': len(union),
        'issue_ns_sha256': digest(union), 'source_rows_sha256': digest(source_rows),
        'cutoff_ns': CUTOFF_NS, 'target_contract': issue_path_contract(),
        'model_fits': 0, 'NN_forwards': 0, 'optimizer_updates': 0, 'normalization_fits': 0, 'prior_fits': 0,
        'feature_payloads_copied': 0, 'TEST_accessed': False, 'M1_used': False,
        'elapsed_seconds': time.monotonic() - started, 'predictive_utility_proven': False,
        'economic_edge_proven': False, 'research_points_all_complete': False}


def materialize_raw(plan, root, tape):
    """One full continuous gather; complete reusable RAW phase, no event scan."""
    started = time.monotonic(); root = _check_root(root); _validate_contract(plan, tape)
    need(type(plan.get('max_statistical_level_fit_populations')) is int
         and plan['max_statistical_level_fit_populations'] == 4, 'EXACT_STATISTICAL_FIT_BUDGET')
    names = ['RAW_TARGETS.npz', 'RAW_ARRAY_HEADERS.json', 'RAW_CERTIFICATE.json',
             'COVERAGE.json', 'DATASET.json', 'RAW_PHASE_COMPLETE.json']
    for fold in FOLDS:
        names += [fold + '_FOLD_INDEX.npz', fold + '_FIT_LEVELS.json']
    _fresh(root, names)
    source, manifests, axes, union, source_rows = _axes(plan)
    _phase('RAW_CONTINUOUS_START', rows=len(union), logical_original_rows=sum(len(v['issue_ns']) for v in axes.values()))
    start = time.monotonic()
    raw = tape.gather_issue_path(union, fold_upper_ns=CUTOFF_NS, fit_levels=None)
    raw_seconds = time.monotonic() - start
    need(np.array_equal(raw['issue_ns'], union) and raw['events'] is None
         and raw['event_labels_generated'] is False and raw['issue_path_contract'] == plan['target_contract'],
         'ONE_RAW_GATHER')
    raw_arrays = {key: value for key, value in raw.items() if isinstance(value, np.ndarray)}
    raw_arrays['native_source_row'] = raw_arrays.pop('source_row')
    raw_arrays['source_rows'] = source_rows.copy()
    raw_ref = _publish_npz(root, 'RAW_TARGETS.npz', raw_arrays)
    header_ref = publish_json(root, 'RAW_ARRAY_HEADERS.json', _headers(raw_arrays))
    raw_cert = publish_json(root, 'RAW_CERTIFICATE.json', {
        'schema_version': SCHEMA + '_raw_certificate', 'arrays': raw_ref, 'array_headers': header_ref,
        'rows': len(union), 'issue_ns_sha256': digest(union), 'source_rows_sha256': digest(source_rows),
        'native_source_rows_sha256': digest(raw['source_row']), 'source_dataset': plan['inputs']['state_dataset'],
        'native_manifest': plan['inputs']['native_manifest'], 'raw_tape': plan['inputs']['raw_tape'],
        'target_contract': plan['target_contract'], 'cutoff_ns': CUTOFF_NS,
        'raw_continuous_gathers': 1, 'feature_payloads_copied': 0, 'TEST_rows': 0})
    _phase('RAW_CONTINUOUS_COMPLETE', rows=len(union), compute_seconds=raw_seconds)
    clock = _clock(tape, union)
    raw_coverage = coverage(raw)
    folds, group_coverage, timings = {}, {}, {}
    for fold in FOLDS:
        fold_start = time.monotonic(); manifest = manifests[fold]
        _phase('FOLD_LEVELS_START', fold_id=fold)
        index = {}
        for population in ('fit', 'score'):
            ax = axes[fold + '_' + population]
            for key in ('union_rows', 'issue_ns', 'source_rows'):
                index[population + '_' + key] = ax[key]
        index_ref = _publish_npz(root, fold + '_FOLD_INDEX.npz', index)
        fit_axis = axes[fold + '_fit']
        fit_path = project_raw(raw, fit_axis['union_rows'], cutoff_ns=manifest['fit']['upper_ns'], tape=tape, clock=clock)
        levels_document, _, _ = fit_levels(fit_path, fold_id=fold,
            source_ref=tape.source_ref, original_population={
                **{key: manifest['fit'][key] for key in ('rows', 'lower_ns', 'upper_ns', 'issue_ns_sha256', 'source_rows_sha256')},
                'arrays': fit_axis['arrays'], 'certificate': fit_axis['certificate']})
        levels_ref = publish_json(root, fold + '_FIT_LEVELS.json', levels_document)
        populations = {}
        for population in ('fit', 'score'):
            ax = axes[fold + '_' + population]
            path = fit_path if population == 'fit' else project_raw(
                raw, ax['union_rows'], cutoff_ns=ax['descriptor']['upper_ns'], tape=tape, clock=clock)
            group_coverage[fold + '_' + population.upper()] = coverage(path)
            populations[population] = {
                **{key: ax['descriptor'][key] for key in ('rows', 'lower_ns', 'upper_ns', 'issue_ns_sha256', 'source_rows_sha256')},
                'original_arrays': ax['arrays'], 'original_certificate': ax['certificate']}
        folds[fold] = {'old_fold_manifest': plan['inputs'][fold + '_manifest'], 'index_arrays': index_ref,
                       'levels': levels_ref, 'populations': populations}
        timings[fold] = time.monotonic() - fold_start
        _phase('FOLD_LEVELS_COMPLETE', fold_id=fold, seconds=timings[fold])
        del fit_path
    coverage_ref = publish_json(root, 'COVERAGE.json', {'schema_version': SCHEMA + '_coverage',
        'raw_whole_population': raw_coverage, 'own_fold_populations': group_coverage,
        'support_is_not_predictive_utility': True, 'conditional_positive_level_domain_is_not_population_deletion': True})
    report = {**_common_report('raw', union, source_rows, started),
        'status': 'COMPLETE_FULL_POPULATION_RAW_TARGET_MEASUREMENT',
        'logical_original_rows': sum(len(v['issue_ns']) for v in axes.values()),
        'raw_targets': raw_ref, 'raw_array_headers': header_ref, 'raw_certificate': raw_cert,
        'coverage': coverage_ref, 'folds': folds, 'raw_continuous_gathers': 1,
        'target_level_fit_populations': 4, 'statistical_level_fit_populations': 4, 'target_level_domain': 'strictly_positive_mfe_atr',
        'event_projections': 0, 'generic_targets_available': False,
        'raw_compute_seconds': raw_seconds, 'level_projection_seconds_by_fold': timings}
    dataset_ref = publish_json(root, 'DATASET.json', report)
    completion = publish_json(root, 'RAW_PHASE_COMPLETE.json', {
        'schema_version': SCHEMA + '_phase_complete', 'status': 'COMPLETE', 'materialization_stage': 'raw',
        'dataset': dataset_ref, 'raw_targets': raw_ref, 'raw_array_headers': header_ref,
        'raw_certificate': raw_cert, 'coverage': coverage_ref,
        'fold_outputs': {fold: {'index_arrays': folds[fold]['index_arrays'], 'levels': folds[fold]['levels']} for fold in FOLDS},
        'issue_ns_sha256': digest(union), 'rows': len(union), 'partial_cache_usable': False})
    _phase('RAW_PHASE_COMPLETE', rows=len(union), seconds=report['elapsed_seconds'], completion=completion)
    return {**report, 'dataset': dataset_ref, 'phase_completion': completion}


def _load_raw_parent(plan, tape):
    complete = read(plan['inputs']['raw_parent'])
    need(complete['schema_version'] == SCHEMA + '_phase_complete'
         and complete['status'] == 'COMPLETE' and complete['materialization_stage'] == 'raw', 'CLOSED_RAW_PHASE')
    parent = read(complete['dataset']); cert = read(complete['raw_certificate'])
    need(parent['materialization_stage'] == 'raw' and parent['raw_continuous_gathers'] == 1
         and parent['event_projections'] == 0 and parent['target_contract'] == plan['target_contract']
         and parent['cutoff_ns'] == CUTOFF_NS
         and parent['raw_targets'] == complete['raw_targets'] == cert['arrays']
         and parent['raw_array_headers'] == complete['raw_array_headers'] == cert['array_headers']
         and cert['native_manifest'] == plan['inputs']['native_manifest']
         and cert['raw_tape'] == plan['inputs']['raw_tape']
         and cert['source_dataset'] == plan['inputs']['state_dataset'], 'RAW_PARENT_IDENTITY')
    binding = complete['raw_targets']; need(ref(binding['path']) == binding, 'RAW_PARENT_BYTES')
    headers = read(complete['raw_array_headers'])
    with np.load(binding['path'], allow_pickle=False) as archive:
        need(set(archive.files) == set(headers), 'RAW_PARENT_INVENTORY')
        raw = {key: archive[key] for key in archive.files}
    need(_headers(raw) == headers, 'RAW_PARENT_HEADERS')
    raw['source_row'] = raw.pop('native_source_row')
    source_rows = raw.pop('source_rows')
    need(digest(raw['issue_ns']) == parent['issue_ns_sha256'] == complete['issue_ns_sha256']
         and len(raw['issue_ns']) == parent['rows'] == complete['rows']
         and digest(source_rows) == parent['source_rows_sha256'], 'RAW_PARENT_AXES')
    for fold in FOLDS:
        out = complete['fold_outputs'][fold]
        need(out['index_arrays'] == parent['folds'][fold]['index_arrays']
             and out['levels'] == parent['folds'][fold]['levels']
             == plan['inputs'][fold + '_fit_levels'], 'EXACT_RAW_LEVELS_' + fold)
        need(ref(out['index_arrays']['path']) == out['index_arrays'], 'RAW_INDEX_BYTES')
    return parent, raw, source_rows


def _load_levels(binding, *, expected):
    document = read(binding)
    need(document['contract_sha256'] == _seal({k: v for k, v in document.items() if k != 'contract_sha256'})['contract_sha256']
         and document['schema_version'] == SCHEMA + '_fit_levels'
         and document['domain'] == 'strictly_positive_mfe_atr'
         and document['original_population'] == expected, 'FROZEN_LEVEL_IDENTITY')
    known = np.asarray(document['level_known'], np.bool_)
    levels = np.asarray(document['levels_atr'], np.float64)
    need(known.shape == levels.shape == (5, 2, 4)
         and np.isfinite(levels[known]).all() and np.all(levels[known] > 0)
         and np.isnan(levels[~known]).all()
         and digest(levels) == document['levels_array_sha256']
         and digest(known) == document['level_known_sha256'], 'FROZEN_LEVEL_VALUES')
    return document, levels, known


def materialize_events(plan, root, tape):
    """Reuse only a completed authenticated RAW phase; never recompute continuous targets."""
    started = time.monotonic(); root = _check_root(root); _validate_contract(plan, tape)
    names = ['COVERAGE.json', 'DATASET.json', 'EVENTS_PHASE_COMPLETE.json']
    for fold in FOLDS:
        names += [fold + '_MODEL_SCHEMA.json']
        for population in ('FIT', 'SCORE'):
            names += [fold + '_' + population + '_TARGETS.npz', fold + '_' + population + '_CERTIFICATE.json']
    _fresh(root, names)
    parent, raw, source_rows = _load_raw_parent(plan, tape)
    _, manifests, axes, union, canonical_rows = _axes(plan)
    need(np.array_equal(union, raw['issue_ns']) and np.array_equal(canonical_rows, source_rows), 'SAME_RAW_EVENT_AXES')
    clock = _clock(tape, union)
    folds, group_coverage, timings = {}, {}, {}
    for fold in FOLDS:
        fold_start = time.monotonic(); manifest = manifests[fold]
        levels_ref = plan['inputs'][fold + '_fit_levels']
        expected = {**{key: manifest['fit'][key] for key in ('rows', 'lower_ns', 'upper_ns', 'issue_ns_sha256', 'source_rows_sha256')},
                    'arrays': axes[fold + '_fit']['arrays'], 'certificate': axes[fold + '_fit']['certificate']}
        document, levels, level_known = _load_levels(levels_ref, expected=expected)
        need(document['native_source_ref'] == dict(tape.source_ref)
             and document['fit_cutoff_ns'] == manifest['fit']['upper_ns']
             and document['fit_issue_ns_sha256'] == manifest['fit']['issue_ns_sha256']
             and document['target_contract_sha256'] == plan['target_contract']['contract_sha256'], 'EVENT_LEVEL_BINDING')
        schema = model_schema(fold, levels_ref); schema_ref = publish_json(root, fold + '_MODEL_SCHEMA.json', schema)
        fold_result = {'old_fold_manifest': plan['inputs'][fold + '_manifest'],
            'index_arrays': parent['folds'][fold]['index_arrays'], 'levels': levels_ref,
            'model_schema': schema_ref, 'populations': {}}
        _phase('FOLD_EVENTS_START', fold_id=fold)
        for population in ('fit', 'score'):
            start = time.monotonic(); ax = axes[fold + '_' + population]; cutoff = ax['descriptor']['upper_ns']
            path = project_raw(raw, ax['union_rows'], cutoff_ns=cutoff, tape=tape, clock=clock)
            path['_cutoff_ns'] = cutoff
            events = project_events(path, tape, levels, level_known)
            generic = _generic(path, events, schema)
            model_targets(generic, schema)
            arrays = {key: value for key, value in path.items() if isinstance(value, np.ndarray)}
            arrays['native_source_row'] = arrays.pop('source_row')
            arrays['source_rows'] = ax['source_rows'].copy()
            arrays.update({'path_event_' + key: value for key, value in events.items()})
            arrays.update(generic)
            need(np.all(generic['regression_available_ns'][generic['regression_mask']] < cutoff)
                 and np.all(generic['event_available_ns'][generic['event_mask']] < cutoff), 'OWN_FOLD_AVAILABLE_MASKS')
            stem = fold + '_' + population.upper()
            binding = _publish_npz(root, stem + '_TARGETS.npz', arrays)
            certificate = publish_json(root, stem + '_CERTIFICATE.json', {
                'schema_version': SCHEMA + '_population_certificate', 'fold_id': fold,
                'population_role': population.upper(), 'arrays': binding, 'array_headers': _headers(arrays),
                'model_schema': schema_ref, 'levels': levels_ref, 'raw_parent': plan['inputs']['raw_parent'],
                'index_arrays': fold_result['index_arrays'], 'original_arrays': ax['arrays'], 'original_certificate': ax['certificate'],
                'source_dataset': manifest['source_dataset'], 'source_snapshot': manifest['source_snapshot'],
                **{key: ax['descriptor'][key] for key in ('rows', 'lower_ns', 'upper_ns', 'issue_ns_sha256', 'source_rows_sha256')},
                'target_contract_sha256': schema['contract_sha256'], 'native_source_row_sha256': digest(path['source_row']),
                'features_copied': 0, 'TEST_rows': 0, 'M1_used': False})
            fold_result['populations'][population] = {'arrays': binding, 'certificate': certificate, 'model_schema': schema_ref}
            group_coverage[stem] = coverage(path, events)
            timings[stem] = time.monotonic() - start
            _phase('POPULATION_EVENTS_COMPLETE', fold_id=fold, population=population,
                   rows=len(path['issue_ns']), seconds=timings[stem])
            del path, events, arrays, generic
        timings[fold] = time.monotonic() - fold_start
        folds[fold] = fold_result
    coverage_ref = publish_json(root, 'COVERAGE.json', {
        'schema_version': SCHEMA + '_event_coverage', 'own_fold_populations': group_coverage,
        'unique_observed_result_bars_are_not_independent_price_episodes': True})
    report = {**_common_report('events', union, source_rows, started),
        'status': 'COMPLETE_FULL_POPULATION_EVENT_PROJECTION', 'raw_parent': plan['inputs']['raw_parent'],
        'coverage': coverage_ref, 'folds': folds, 'raw_continuous_gathers': 0, 'target_level_fit_populations': 0, 'statistical_level_fit_populations': 0,
        'event_projections': 8, 'generic_targets_available': True, 'event_seconds_by_fold_population': timings}
    dataset_ref = publish_json(root, 'DATASET.json', report)
    completion = publish_json(root, 'EVENTS_PHASE_COMPLETE.json', {
        'schema_version': SCHEMA + '_phase_complete', 'status': 'COMPLETE', 'materialization_stage': 'events',
        'dataset': dataset_ref, 'coverage': coverage_ref, 'fold_outputs': folds,
        'raw_parent': plan['inputs']['raw_parent'], 'partial_cache_usable': False})
    _phase('EVENTS_PHASE_COMPLETE', rows=len(union), seconds=report['elapsed_seconds'], completion=completion)
    return {**report, 'dataset': dataset_ref, 'phase_completion': completion}


def materialize(plan, root, tape):
    """Explicit stage only; no implicit continuation from RAW to event projection."""
    stage = plan.get('materialization_stage')
    need(stage in ('raw', 'events'), 'EXPLICIT_MATERIALIZATION_STAGE')
    return materialize_raw(plan, root, tape) if stage == 'raw' else materialize_events(plan, root, tape)
