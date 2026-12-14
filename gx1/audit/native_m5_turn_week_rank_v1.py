"""Fixed same-week ranking of the issued M15 +15 first-turn forecasts."""

from datetime import date
from math import fsum

import numpy as np

from gx1.audit import native_future_state_accuracy_bias_metrics_v1 as rank
from gx1.audit import native_m5_turn_quiet_readout_score_v1 as turn_score
from gx1.contracts import market_state_native_m5_targets_v1 as targets


ARMS = turn_score.ARMS
DAY_NS = 86_400_000_000_000
WEEK_NS = 7 * DAY_NS
EPOCH_TO_FIRST_MONDAY_DAYS = 4
STARTS = (("DOWN", 0), ("UP", 1))
METRIC_WEIGHTS = {
    "AUC": "pair_mass",
    "positive_AP": "positive_mass",
    "negative_AP": "negative_mass",
}


def _need(ok, field):
    if not ok:
        raise ValueError("M15_TURN_WEEK_RANK_" + field)


def _validate(issue_ns, known, hit, event_ids, start_mode, logits):
    _need(isinstance(issue_ns, np.ndarray) and issue_ns.ndim == 1 and issue_ns.dtype == np.int64
          and len(issue_ns) > 0 and issue_ns[0] > 0 and np.all(issue_ns[1:] > issue_ns[:-1])
          and np.all(issue_ns % targets.TICK_NS == 0), "EXACT_ISSUE_AXIS")
    _need(all(isinstance(v, np.ndarray) and v.shape == issue_ns.shape and v.dtype == np.bool_
              for v in (known, hit)) and not np.any(hit & ~known), "EXACT_KNOWN_HIT_MASKS")
    _need(isinstance(start_mode, np.ndarray) and start_mode.shape == issue_ns.shape
          and start_mode.dtype.kind == "i" and np.all((start_mode >= -1) & (start_mode <= 1))
          and not np.any(known & (start_mode == -1)), "EXACT_START_MODES")
    _need(isinstance(event_ids, np.ndarray) and event_ids.shape == issue_ns.shape
          and event_ids.dtype == np.dtype(targets.DIRECTION_PATH_ARRAY_DTYPES["first_event_id"])
          and np.array_equal(event_ids != b"", hit), "EXACT_POSITIVE_EVENT_IDS")
    _need(isinstance(logits, dict) and set(logits) == set(ARMS), "EXACT_FROZEN_ARMS")
    for arm in ARMS:
        z = logits[arm]
        _need(isinstance(z, np.ndarray) and z.shape == issue_ns.shape and z.dtype == np.float64
              and np.isfinite(z[start_mode != -1]).all() and np.isnan(z[start_mode == -1]).all(),
              "EXACT_FROZEN_LOGITS:" + arm)


def _iso_week(week):
    monday = np.datetime64(EPOCH_TO_FIRST_MONDAY_DAYS + 7 * int(week), "D")
    calendar = date.fromisoformat(str(monday)).isocalendar()
    return f"{calendar.year}-W{calendar.week:02d}"


def _rank(z, y, w, pair_mass):
    if not pair_mass:
        return dict.fromkeys(METRIC_WEIGHTS)
    order = np.argsort(z, kind="stable")
    values, labels, mass = z[order], y[order], w[order]
    groups = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1]
    positive = np.add.reduceat(mass * labels, groups)
    negative = np.add.reduceat(mass * ~labels, groups)
    total = positive + negative
    above_positive = np.cumsum(positive[::-1])[::-1]
    above_total = np.cumsum(total[::-1])[::-1]
    below_negative = np.cumsum(negative)
    return {
        "AUC": rank._review_weighted_auc(z, y, w),
        "positive_AP": float(np.dot(positive, above_positive / above_total) / above_positive[0]),
        "negative_AP": float(np.dot(negative, below_negative / np.cumsum(total)) / below_negative[-1]),
    }


def _summarize(cells, selected, known, hit, event_ids, weights):
    comparable = [b for b in cells if b["pair_mass"] > 0]
    positive = selected & hit
    negative = selected & known & ~hit
    result = {
        "issues": int(np.count_nonzero(selected)),
        "known": int(np.count_nonzero(selected & known)),
        "negative_issues": int(np.count_nonzero(negative)),
        "positive_issues": int(np.count_nonzero(positive)),
        "unique_positive_events": int(np.unique(event_ids[positive]).size),
        "positive_mass": float(weights[positive].sum()),
        "negative_mass": float(weights[negative].sum()),
        "right_censored": int(np.count_nonzero(selected & ~known)),
        "active_ISO_weeks": sorted({b["ISO_week"] for b in cells if b["known"]}),
        "comparable_ISO_weeks": sorted({b["ISO_week"] for b in comparable}),
        "cells": len(cells),
        "comparable_cells": len(comparable),
        "metric_mass": {key: fsum(b[source] for b in comparable) for key, source in METRIC_WEIGHTS.items()},
    }
    result["arms"] = {
        arm: {
            key: (fsum(b["arms"][arm][key] * b[source] for b in comparable) / result["metric_mass"][key]
                  if comparable else None)
            for key, source in METRIC_WEIGHTS.items()
        }
        for arm in ARMS
    }
    return result


def analyze(issue_ns, known, hit, event_ids, start_mode, logits):
    """Return row-weighted and equal-positive-event local rank on matched axes.

    Start modes are -1 for UNKNOWN, 0 for DOWN and 1 for UP. IDs are S64
    and populated only for known hits. Logits are NaN on UNKNOWN starts.
    The caller authenticates the frozen scores, issue axis and target ancestry.
    """
    _validate(issue_ns, known, hit, event_ids, start_mode, logits)
    weeks = (issue_ns - EPOCH_TO_FIRST_MONDAY_DAYS * DAY_NS) // WEEK_NS
    unique_weeks = np.unique(weeks[start_mode != -1])
    groups = []
    for week in unique_weeks:
        for side, mode in STARTS:
            take = (weeks == week) & (start_mode == mode)
            if np.any(take):
                groups.append((_iso_week(week), side, take))

    row_weights = np.ones(len(issue_ns), dtype=np.float64)
    _, event_index, event_counts = np.unique(event_ids[hit], return_inverse=True, return_counts=True)
    event_weights = row_weights.copy()
    event_weights[hit] /= event_counts[event_index]
    result = {
        "unknown_start_issues": int(np.count_nonzero(start_mode == -1)),
        "unique_positive_events": len(event_counts),
        "objective": "M15 first turn within +15 minutes",
        "conditioning": "UTC ISO week and confirmed issue-time start direction",
        "reports": {},
    }
    for scheme, weights in (("issue", row_weights), ("equal_positive_event", event_weights)):
        cells = []
        for week, side, take in groups:
            usable = take & known
            y, w = hit[usable], weights[usable]
            positive, negative = float(w[y].sum()), float(w[~y].sum())
            pair_mass = positive * negative
            cells.append({
                "ISO_week": week, "start_direction": side,
                "issues": int(np.count_nonzero(take)), "known": len(y),
                "positive_issues": int(np.count_nonzero(y)), "negative_issues": int(np.count_nonzero(~y)),
                "positive_mass": positive, "negative_mass": negative, "pair_mass": pair_mass,
                "unique_positive_events": int(np.unique(event_ids[take & hit]).size),
                "arms": {arm: _rank(logits[arm][usable], y, w, pair_mass) for arm in ARMS},
            })
        result["reports"][scheme] = {
            "cells": cells,
            "by_start": {
                side: _summarize([b for b in cells if b["start_direction"] == side],
                                 start_mode == mode, known, hit, event_ids, weights)
                for side, mode in STARTS
            },
            "pooled": _summarize(cells, start_mode != -1, known, hit, event_ids, weights),
        }
    return result
