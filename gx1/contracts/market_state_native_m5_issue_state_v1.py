"""Select the native five-timeframe current state at exact M5 closes."""

import numpy as np

from gx1.contracts import market_state_native_m5_targets_v1 as targets


def gather_issue_current_state(native_tape, state_tape, issue_ns):
    """Return immutable issue axes and current masks from the owned causal tape.

    The caller supplies a source admitted for the issue times. This function
    checks source identity and causal state clocks without projecting future
    labels or requiring any horizon to be mature.
    """
    targets._need(
        isinstance(native_tape, targets.NativeM5Targets)
        and isinstance(state_tape, targets.NativeDynamicTransitionTape)
        and targets._dynamic_plain(state_tape.metadata['contract']) == targets.dynamic_transition_contract()
        and targets._dynamic_plain(state_tape.metadata['source_identity']) == targets._dynamic_source_identity(native_tape),
        'ISSUE_STATE_TAPE_IDENTITY',
    )
    clock, source_rows = native_tape.issue_ns, native_tape.source_row
    arrays = state_tape.arrays
    targets._need(
        clock.dtype == source_rows.dtype == np.int64 and clock.ndim == 1
        and clock.size > 0 and clock.shape == source_rows.shape
        and source_rows[0] >= 0 and np.all(np.diff(source_rows) > 0)
        and clock[0] > 0 and np.all(np.diff(clock) > 0) and np.all(clock % targets.TICK_NS == 0)
        and clock[-1] < native_tape.cutoff_ns
        and np.array_equal(arrays['close_ns'], clock) and np.array_equal(arrays['source_rows'], source_rows),
        'ISSUE_STATE_SOURCE_AXIS',
    )
    targets._need(
        isinstance(issue_ns, np.ndarray) and issue_ns.dtype == np.int64 and issue_ns.ndim == 1
        and issue_ns.size > 0 and issue_ns[0] > 0 and np.all(np.diff(issue_ns) > 0)
        and np.all(issue_ns % targets.TICK_NS == 0),
        'ISSUE_STATE_ISSUE_AXIS',
    )
    positions = np.searchsorted(clock, issue_ns)
    targets._need(
        np.all(positions < clock.size) and np.array_equal(clock[positions], issue_ns),
        'ISSUE_STATE_EXACT_CLOSE',
    )

    shape = (clock.size, len(targets.TIMEFRAMES))
    for key, dtype in (
        ('activity', np.bool_), ('activity_known', np.bool_), ('direction_known', np.bool_),
        ('direction', np.int8), ('atr_available_ns', np.int64), ('anchor_atr_available_ns', np.int64),
    ):
        value = arrays.get(key)
        targets._need(
            isinstance(value, np.ndarray) and value.dtype == dtype and value.shape == shape,
            'ISSUE_STATE_HEADER:' + key,
        )
    anchor_clock = arrays['anchor_atr_available_ns'][positions]
    targets._need(
        np.all(arrays['atr_available_ns'][positions] <= issue_ns[:, None])
        and np.all(anchor_clock <= issue_ns[:, None]),
        'ISSUE_STATE_CAUSAL_AVAILABILITY',
    )

    activity = arrays['activity'][positions]
    activity_known = arrays['activity_known'][positions]
    direction = arrays['direction'][positions]
    direction_known = arrays['direction_known'][positions]
    targets._need(np.all(~activity | activity_known), 'ISSUE_STATE_ACTIVITY_MASK')
    targets._need(
        np.all(np.where(direction_known, (direction == -1) | (direction == 1), direction == 0)),
        'ISSUE_STATE_DIRECTION_MASK',
    )
    targets._need(np.all(anchor_clock[direction_known] > 0), 'ISSUE_STATE_KNOWN_ANCHOR')
    result = {
        'issue_ns': issue_ns,
        'source_rows': source_rows[positions],
        'current_activity': activity,
        'current_activity_known': activity_known,
        'current_up': direction_known & (direction == 1),
        'current_direction_known': direction_known,
    }
    return {key: targets._owned(value) for key, value in result.items()}
