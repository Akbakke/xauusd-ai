"""Apply the frozen M15 first-turn readout to a closed native issue prefix."""

import numpy as np

from gx1.audit import native_m5_frozen_turn_issue_predict_v1 as predictor
from gx1.audit import native_m5_turn_quiet_reference_v1 as reference
from gx1.contracts import market_state_native_m5_issue_state_v1 as issue_state
from gx1.contracts.market_state_native_m5_targets_v1 import NativeM5Targets


def forecast_issue(native_tape, state_tape, *, issue_ns, source_row, latent, fit_cell):
    """Issue from the supplied prefix at the authenticated encoder row.

    The caller authenticates the source version, the fitted readout and the
    encoder output for this issue and source row. The native prefix must end
    at that issue. No future target or maturity input is needed.
    """
    if not all(isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))
               and 0 <= int(value) <= np.iinfo(np.int64).max for value in (issue_ns, source_row)):
        raise ValueError("PROSPECTIVE_TURN_ISSUE_ENCODER_AXES")
    issue_ns, source_row = int(issue_ns), int(source_row)
    if issue_ns < predictor.FROZEN_FIT_CUTOFF_NS:
        raise ValueError("PROSPECTIVE_TURN_ISSUE_AFTER_FROZEN_FIT")
    if (not isinstance(native_tape, NativeM5Targets) or not isinstance(native_tape.issue_ns, np.ndarray)
            or native_tape.issue_ns.ndim != 1 or not native_tape.issue_ns.size
            or native_tape.issue_ns[-1] != issue_ns):
        raise ValueError("PROSPECTIVE_TURN_ISSUE_EXACT_LATEST_CLOSE")

    current = issue_state.gather_issue_current_state(native_tape, state_tape, np.array([issue_ns], dtype=np.int64))
    if current["source_rows"][0] != source_row:
        raise ValueError("PROSPECTIVE_TURN_ISSUE_EXACT_SOURCE_ROW")

    timeframe = predictor.TIMEFRAME_INDEX
    state_code = reference.own_state(current, timeframe)[0]
    result = predictor.forecast(latent, state_code, current["current_direction_known"][0, timeframe],
                                current["current_up"][0, timeframe], fit_cell)
    return {**result, "issue_ns": issue_ns, "source_row": source_row,
            "current_activity": bool(current["current_activity"][0, timeframe]),
            "current_activity_known": bool(current["current_activity_known"][0, timeframe])}
