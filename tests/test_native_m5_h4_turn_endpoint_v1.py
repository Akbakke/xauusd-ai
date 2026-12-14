import json

import numpy as np
import pytest

from gx1.audit import native_m5_h4_turn_endpoint_v1 as tally


def _archive_case():
    month_index = np.repeat(np.arange(1, 6, dtype=np.int8), 12)
    n = len(month_index)
    labels = {
        key: np.full(tally.targets._direction_path_shape(key, n), -1 if dtype == "<i8" else 0, dtype=dtype)
        for key, dtype in tally.targets.DIRECTION_PATH_ARRAY_DTYPES.items() if key in tally.LABEL_KEYS
    }
    # Bytes are initialized as truly empty rather than the string form of zero.
    labels["first_event_id"].fill(b"")
    column, lead = tally.TF_INDEX, tally.LEAD_INDEX
    tick = tally.targets.TICK_NS
    local_issues = np.r_[np.arange(10), [48, 49]]
    for month, lower in enumerate(tally.later.MONTH_EDGES[:-1]):
        first = month * len(local_issues)
        rows = np.arange(first, first + len(local_issues))
        issue = lower + (2 * 288 + local_issues) * tick
        source = 1000 * (month + 1) + local_issues
        labels["issue_ns"][rows] = issue
        labels["source_rows"][rows] = source
        labels["endpoint_source_rows"][rows, lead] = source + 100
        labels["endpoint_source_rows"][first + 9, lead] = -1
        start_known = np.arange(len(rows)) != 6
        labels["issue_direction_known"][rows, column] = start_known
        labels["current_direction_known"][rows, column] = start_known
        labels["current_up"][first + np.array([0, 1, 2, 9]), column] = True
        labels["risk_known_through_ns"][rows[start_known], column] = issue[start_known] + 48 * tick
        censored = np.array([3, 4, 9, 11])
        labels["risk_known_through_ns"][first + censored, column] = issue[censored] + 24 * tick
        labels["risk_known_through_ns"][first + 8, column] = issue[8] + 49 * tick

        endpoint_known = [0, 1, 2, 3, 4, 5, 6, 8, 10, 11]
        endpoint_active = [0, 1, 2, 3, 4, 6, 8, 10, 11]
        endpoint_direction_known = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10]
        endpoint_up = [0, 1, 3, 4]
        for key, selected in (
            ("state_activity_known", endpoint_known), ("state_activity", endpoint_active),
            ("state_direction_known", endpoint_direction_known), ("state_up", endpoint_up),
        ):
            labels[key][first + np.array(selected), column, lead] = True
        for row, event_tick, event_name in (
            (1, 12, "shared"), (2, 12, "shared"), (3, 18, "before-censor"),
            (8, 57, "after-query"), (10, 59, "return"),
        ):
            labels["first_event_observed"][first + row, column] = True
            labels["first_event_time_ns"][first + row, column] = issue[0] + event_tick * tick
            labels["first_event_source_rows"][first + row, column] = source[0] + event_tick
            labels["first_event_id"][first + row, column] = f"{month}-{event_name}".encode()
    return labels, month_index


def test_native_turn_and_side_marginals_and_overlap_are_separate():
    labels, months = _archive_case()
    result = tally.analyze(labels, months)
    json.dumps(result, allow_nan=False)
    assert result["lead_minutes"] == 240 and result["common_maturity_minutes"] == 1440
    january = result["monthly"]["2026-01"]
    marginals = january["archived_marginals"]
    assert marginals["side"] == {
        "rows": 12, "QUIET": 1, "activity_UNKNOWN": 2, "active_side_UNKNOWN": 1, "UP": 4, "DOWN": 4,
    }
    assert marginals["quiet"] == {"known_count": 10, "unknown_count": 2, "positive_count": 1, "negative_count": 9}
    assert marginals["first_turn"] == {
        "known_count": 8, "unknown_count": 4, "positive_count": 4, "negative_count": 4,
        "right_censored_count": 3, "unknown_issue_mode_count": 1,
    }
    assert marginals["first_turn_by_start"]["UP"] == {
        "known_count": 3, "unknown_count": 1, "positive_count": 2, "negative_count": 1,
    }
    assert marginals["first_turn_event_universe"]["unique_eligible_event_count"] == 3
    assert result["pooled"]["archived_marginals"]["first_turn_event_universe"]["unique_eligible_event_count"] == 15

    cross = january["observed_cross_tab"]
    assert cross["all"]["confirmed_turn_then_censored"]["UP"] == 1
    assert cross["all"]["right_censored_without_confirmed_turn"]["endpoint_absent"] == 1
    assert cross["all"]["no_confirmed_turn"]["activity_UNKNOWN"] == 1
    assert cross["all"]["no_confirmed_turn"]["QUIET"] == 1
    assert cross["all"]["right_censored_without_confirmed_turn"]["active_side_UNKNOWN"] == 1
    assert cross["UNKNOWN"]["start_UNKNOWN"]["DOWN"] == 1

    main = january["primary"]["all"]
    assert main["rows"] == 5
    assert main["counts"] == {
        "no_confirmed_turn": {"same": 2, "opposite": 0}, "confirmed_turn": {"same": 2, "opposite": 1},
    }
    assert main["return_fraction_among_confirmed_turns"] == pytest.approx(2 / 3)
    blocks = main["equal_utc_four_hour_issue_blocks"]
    assert blocks["blocks"] == 2
    assert blocks["return_fraction_among_confirmed_turns"] == pytest.approx(5 / 6)
    assert blocks["cell_fractions"]["confirmed_turn"] == pytest.approx({"same": 0.625, "opposite": 0.125})
    assert main["unique_first_event_ids"] == {
        "any": 2, "same_endpoint_side": 2, "opposite_endpoint_side": 1, "in_both_cells": 1,
    }
    assert january["primary"]["UP"]["rows"] == 3
    assert january["primary"]["DOWN"]["rows"] == 2


@pytest.mark.parametrize(("failure", "error"), [
    ("opposite_without_turn", "CONTINUOUS_NO_TURN_CANNOT_FLIP"),
    ("no_valid_endpoint", "EXACT_ENDPOINT_LABEL_MASKS"),
    ("maturity_at_month_end", "EXACT_COMMON_MATURE_MONTH_AXIS"),
    ("no_current_mode", "EXACT_CURRENT_MODE"),
])
def test_inconsistent_state_or_maturity_fails_closed(failure, error):
    labels, months = _archive_case()
    column, lead = tally.TF_INDEX, tally.LEAD_INDEX
    if failure == "opposite_without_turn":
        labels["state_up"][0, column, lead] = False
    elif failure == "no_valid_endpoint":
        labels["endpoint_source_rows"][0, lead] = -1
    elif failure == "maturity_at_month_end":
        labels["issue_ns"][-1] = tally.later.MONTH_EDGES[-1] - tally.turn.LEADS_NS[-1]
    else:
        labels["current_direction_known"][0, column] = False
    with pytest.raises(ValueError, match=error):
        tally.analyze(labels, months)
