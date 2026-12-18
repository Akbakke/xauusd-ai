"""Project exact five-TF archived state onto the 2019 and 2020 study folds."""

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np

from gx1.audit import native_m5_price_path_research_v1 as raw_owner
from gx1.contracts import market_state_native_m5_targets_v1 as target

_STATE_ROOT = (Path('/home/andre2/GX1_RUNS/GX1_DIRECTION_LOW_ADVERSE_20261203_001')
               / 'M5_DYNAMIC_STATE_TRANSITION_DATA_20261208_001')
_STATE_CUTOFF_NS = 1767225600000000000
_RAW_CUTOFF_NS = 1782864000000000000
_STATE_ROWS = 1180579
_MINUTE_NS = 60_000_000_000
TIMEFRAMES = ('M5', 'M15', 'H1', 'H4', 'D1')
LEAD_MINUTES = (5, 15, 60, 240, 1440)
FOLD_EDGES_NS = tuple(int(np.datetime64(stamp, 'ns').astype(np.int64)) for stamp in (
    '2019-01-01', '2020-01-01', '2020-04-01', '2020-07-01', '2020-10-01', '2021-01-01',
))
_STATE_FIELDS = {
    'activity': np.bool_, 'activity_known': np.bool_,
    'direction': np.int8, 'direction_known': np.bool_,
}
_CLOCK_FIELDS = ('atr_available_ns', 'anchor_atr_available_ns')
_ARRAY_DTYPES = {'close_ns': np.int64, 'source_rows': np.int64, **_STATE_FIELDS,
                 **dict.fromkeys(_CLOCK_FIELDS, np.int64)}


def _need(condition, detail):
    if not condition:
        raise ValueError('EARLY_DEVELOPMENT_TARGETS_' + detail)


def bindings():
    """Return fixed archive and lineage references without opening files."""
    from gx1.audit.native_m5_h1_m5_later_dev_v1 import later_inputs

    earlier = later_inputs()
    refs = {key: earlier[key] for key in ('native_manifest', 'raw_plan', 'raw_result', 'raw_terminal', 'raw_tape')}
    refs['state_certificate'] = earlier['train_state_certificate']
    refs['state_tape'] = {
        'path': str(_STATE_ROOT / 'DYNAMIC_STATE_TAPE.npz'),
        'sha256': '3de54482725ac5654731c6977867198ede9c2d5ebd4f76688881f6e94a2a6185',
    }
    return refs


def inspect(refs=None):
    """Authenticate source and state lineage without hashing or decoding either NPZ."""
    expected = bindings()
    if refs is None:
        refs = expected
    _need(refs == expected, 'EXACT_REFERENCES')
    plan, result, terminal = (raw_owner.read(refs[key]) for key in ('raw_plan', 'raw_result', 'raw_terminal'))
    manifest = raw_owner.read(refs['native_manifest'])
    cert = raw_owner.read(refs['state_certificate'])
    source = plan['source_spec']
    _need(terminal['status'] == 'COMPLETE' and terminal['exit_code'] == 0
          and result['status'] == 'COMPLETE_NATIVE_M5_BAR_DIRECTION_TARGET_AUDIT'
          and terminal['plan'] == result['plan'] == refs['raw_plan']
          and terminal['result'] == refs['raw_result'] and terminal['claim'] == result['claim']
          and terminal['target_tape'] == result['target_tape'] == refs['raw_tape']
          and terminal['source_unchanged'] is result['source_unchanged'] is True
          and terminal['test_data_used'] is result['test_data_used'] is plan['test_data_used'] is False
          and terminal['relaunch_allowed'] is False and terminal['remaining_invocations'] == 0
          and all(result[key] == plan[key] == 0 for key in ('model_forwards', 'normalization_fits', 'optimizer_steps'))
          and source == result['source_spec'] and source['cutoff_ns'] == plan['sealed_test_start_ns'] == _RAW_CUTOFF_NS
          and source['manifest'] == refs['native_manifest']
          and plan['target_contract'] == result['target_contract'] == target.contract(), 'COMPLETED_PRETEST_RAW_LINEAGE')
    identity = cert['state_source_identity']
    state = cert['state_tape']
    contract = target.dynamic_transition_contract()
    _need(manifest['instrument'] == 'XAU_USD' and manifest['timeframe'] == 'M5'
          and manifest['bar_duration_seconds'] == 300 and manifest['prices'] == 'MBA'
          and manifest['market_closure_contract'] == contract['closure_contract']
          and cert['target_contract'] == contract and tuple(contract['timeframes']) == TIMEFRAMES
          and tuple(contract['horizon_minutes']) == LEAD_MINUTES
          and cert['source_manifest'] == identity['source_ref'] == refs['native_manifest']
          and cert['raw_tape'] == refs['raw_tape'] and state['arrays'] == refs['state_tape']
          and cert['fit_cutoff_ns'] == cert['numeric_TRAIN_use_cutoff_ns'] == identity['cutoff_ns'] == _STATE_CUTOFF_NS
          and cert['physical_parent_cutoff_ns'] == _RAW_CUTOFF_NS
          and cert['TEST_rows'] == 0 and cert['M1_used'] is False
          and cert['future_target_metadata_as_forward_input'] is False
          and cert['new_state_ATR_and_target_projection_after_TRAIN_cutoff'] is False
          and identity['rows'] == _STATE_ROWS and len(state['array_headers']) == 20,
          'EXACT_PRETEST_STATE_LINEAGE')
    headers = state['array_headers']
    _need(headers['close_ns']['sha256'] == identity['issue_ns_sha256']
          and headers['source_rows']['sha256'] == identity['source_rows_sha256'], 'STATE_CERTIFIED_AXES')
    return {'refs': expected, 'state_source_identity': identity, 'array_headers': headers}


@dataclass(frozen=True)
class _Archive:
    arrays: MappingProxyType
    fold_edges_ns: tuple = FOLD_EDGES_NS


def open_archive(refs=None, metadata=None, *, fold_edges_ns=FOLD_EDGES_NS):
    """Verify both pre-TEST archives and retain only the bounded early state view.

    Run under the caller's admitted payload guard. The shared historical tape
    contains causal state by close, with no issue-specific target projection.
    """
    from gx1.audit.native_m5_first_hit_opportunity_study_v1 import _dynamic_train_prefix

    checked = inspect(refs)
    _need(metadata is None or metadata == checked, 'EXACT_PRECHECKED_METADATA')
    refs = checked['refs']
    native = _dynamic_train_prefix(raw_owner.load_tape({'inputs': refs}), _STATE_CUTOFF_NS)
    _need(target._dynamic_source_identity(native) == checked['state_source_identity'], 'EXACT_NATIVE_STATE_IDENTITY')
    _need(type(fold_edges_ns) is tuple and len(fold_edges_ns) >= 2
          and all(type(x) is int for x in fold_edges_ns)
          and all(a < b for a, b in zip(fold_edges_ns, fold_edges_ns[1:]))
          and native.issue_ns[0] < fold_edges_ns[0] < fold_edges_ns[-1] <= _STATE_CUTOFF_NS,
          'EXACT_PRETEST_FOLD_INTERVAL')
    stop = int(np.searchsorted(native.issue_ns, fold_edges_ns[-1]))
    _need(0 < stop <= len(native.issue_ns), 'EXACT_EARLY_PREFIX')
    binding = refs['state_tape']
    _need(raw_owner.ref(binding['path']) == binding, 'STATE_ARCHIVE_SHA')
    headers = checked['array_headers']
    values = {}
    with np.load(binding['path'], allow_pickle=False) as archive:
        _need(len(archive.files) == len(headers) and set(archive.files) == set(headers), 'STATE_MEMBER_INVENTORY')
        for key, dtype in _ARRAY_DTYPES.items():
            header = headers[key]
            value = archive[key]
            shape = (_STATE_ROWS,) if key in ('close_ns', 'source_rows') else (_STATE_ROWS, len(TIMEFRAMES))
            _need(value.shape == shape and list(shape) == header['shape']
                  and value.dtype == dtype and value.dtype.str == header['dtype']
                  and raw_owner.digest(value) == header['sha256'], 'STATE_MEMBER:' + key)
            if key in ('close_ns', 'source_rows'):
                reference = native.issue_ns if key == 'close_ns' else native.source_row
                _need(np.array_equal(value, reference), 'RAW_STATE_AXIS:' + key)
            values[key] = target._owned(value[:stop])
            del value
    return _Archive(MappingProxyType(values), fold_edges_ns)


def _positions(archive, issue_ns, source_rows, fold_upper_ns):
    _need(isinstance(archive, _Archive) and type(fold_upper_ns) is int, 'EXACT_FOLD')
    lower_bounds = dict(zip(archive.fold_edges_ns[1:], archive.fold_edges_ns[:-1]))
    _need(fold_upper_ns in lower_bounds, 'EXACT_FOLD')
    _need(isinstance(issue_ns, np.ndarray) and isinstance(source_rows, np.ndarray)
          and issue_ns.dtype == source_rows.dtype == np.int64 and issue_ns.ndim == 1 and len(issue_ns) > 0
          and source_rows.shape == issue_ns.shape and issue_ns[0] >= lower_bounds[fold_upper_ns]
          and issue_ns[-1] < fold_upper_ns and np.all(np.diff(issue_ns) > 0)
          and np.all(issue_ns % target.TICK_NS == 0) and source_rows[0] >= 0
          and np.all(np.diff(source_rows) > 0), 'ISSUE_SOURCE_AXIS')
    clock = archive.arrays['close_ns']
    positions = np.searchsorted(clock, issue_ns)
    _need(np.all(positions < len(clock)) and np.array_equal(clock[positions], issue_ns)
          and np.array_equal(archive.arrays['source_rows'][positions], source_rows), 'EXACT_RAW_CLOSE_AND_ROW')
    return positions


def _check_masks(values, prefix):
    activity, known = values[prefix + 'activity'], values[prefix + 'activity_known']
    direction, direction_known = values[prefix + 'direction'], values[prefix + 'direction_known']
    _need(np.all(~activity | known)
          and np.all(np.where(direction_known, (direction == -1) | (direction == 1), direction == 0)),
          prefix.upper() + 'STATE_DOMAIN')


def gather_current(archive, issue_ns, source_rows, *, fold_upper_ns):
    """Read the causal current state on the exact issue axis without outcomes."""
    positions = _positions(archive, issue_ns, source_rows, fold_upper_ns)
    result = {'issue_ns': issue_ns, 'source_rows': source_rows}
    for key in (*_STATE_FIELDS, *_CLOCK_FIELDS):
        result['current_' + key] = archive.arrays[key][positions]
    current_close = issue_ns[:, None]
    result['current_available_ns'] = np.broadcast_to(current_close, (len(issue_ns), len(TIMEFRAMES)))
    _check_masks(result, 'current_')
    anchor = result['current_anchor_atr_available_ns']
    _need(np.all(result['current_atr_available_ns'] <= current_close)
          and np.all(anchor <= current_close)
          and np.all(anchor[result['current_direction_known']] > 0), 'CAUSAL_CURRENT_CLOCKS')
    result['current_up'] = result['current_direction_known'] & (result['current_direction'] == 1)
    return {key: target._owned(value) for key, value in result.items()}


def gather(archive, issue_ns, source_rows, *, fold_upper_ns):
    """Project each TF at its exact native lead on a common mature issue axis."""
    result = gather_current(archive, issue_ns, source_rows, fold_upper_ns=fold_upper_ns)
    _need(int(issue_ns[-1]) < fold_upper_ns - LEAD_MINUTES[-1] * _MINUTE_NS, 'COMMON_MATURITY')
    # Canonical dynamic projection uses exact close presence, with no nearest
    # close or continuity fill. Timeframe j supplies its own column at lead j.
    a = archive.arrays
    clock = a['close_ns']
    endpoint = issue_ns[:, None] + np.asarray(LEAD_MINUTES, dtype=np.int64) * _MINUTE_NS
    positions = np.searchsorted(clock, endpoint)
    safe = np.minimum(positions, len(clock) - 1)
    observed = (positions < len(clock)) & (clock[safe] == endpoint)
    tf = np.arange(len(TIMEFRAMES))
    future = {'endpoint_ns': endpoint, 'endpoint_observed': observed}
    for key, dtype in _STATE_FIELDS.items():
        value = np.zeros(endpoint.shape, dtype=dtype)
        np.copyto(value, a[key][safe, tf], where=observed)
        future['state_' + key] = value
    _check_masks(future, 'state_')
    future['state_up'] = future['state_direction_known'] & (future['state_direction'] == 1)
    result.update({key: target._owned(value) for key, value in future.items()})
    return result
