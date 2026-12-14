"""Compare confirmed H4 turns with terminal H4 side on the same frozen issues."""

import numpy as np

from gx1.audit import native_m5_h1_dynamic_linear_v1 as side
from gx1.audit import native_m5_h1_m5_later_dev_v1 as later
from gx1.audit import native_m5_turn_quiet_readout_score_v1 as turn
from gx1.contracts import market_state_native_m5_targets_v1 as targets


SCHEMA = "gx1_native_m5_h4_turn_endpoint_v1"
TIMEFRAME = "H4"
TF_INDEX = turn.TIMEFRAMES.index(TIMEFRAME)
LEAD_MINUTES = turn.NATIVE_LEADS[TIMEFRAME]
LEAD_INDEX = turn.HORIZONS.index(LEAD_MINUTES)
LEAD_NS = turn.LEADS_NS[LEAD_INDEX]
STATE_FIELDS = ("state_activity", "state_activity_known", "state_up", "state_direction_known")
LABEL_KEYS = (
    "issue_ns", "source_rows", "endpoint_source_rows", *STATE_FIELDS,
    "first_event_observed", "first_event_time_ns", "first_event_source_rows", "first_event_id",
    "risk_known_through_ns", "issue_direction_known", "current_up", "current_direction_known",
)


def _need(ok, reason):
    if not ok:
        raise ValueError("H4_TURN_ENDPOINT_" + reason)


def _axes(labels, month_index):
    _need(isinstance(labels, dict) and set(labels) == set(LABEL_KEYS), "EXACT_ARCHIVE_LABEL_KEYS")
    issue = labels["issue_ns"]
    _need(isinstance(issue, np.ndarray) and issue.dtype == np.int64 and issue.ndim == 1 and issue.size > 0
          and issue[0] > 0 and np.all(issue % targets.TICK_NS == 0)
          and np.all(issue[1:] > issue[:-1]), "EXACT_ISSUE_AXIS")
    for key in LABEL_KEYS:
        turn.existing._array(labels, key, targets._direction_path_shape(key, len(issue)),
                             targets.DIRECTION_PATH_ARRAY_DTYPES[key])
    source = labels["source_rows"]
    _need(source[0] >= 0 and np.all(source[1:] > source[:-1]), "EXACT_SOURCE_AXIS")
    edges = np.asarray(later.MONTH_EDGES, dtype=np.int64)
    _need(isinstance(month_index, np.ndarray) and month_index.shape == issue.shape
          and np.issubdtype(month_index.dtype, np.integer)
          and np.array_equal(np.unique(month_index), np.arange(1, len(later.MONTHS) + 1))
          and np.array_equal(month_index, np.searchsorted(edges, issue, side="right"))
          and np.all(issue < edges[month_index] - turn.LEADS_NS[-1]), "EXACT_COMMON_MATURE_MONTH_AXIS")
    return issue


def _cross_tab(path, outcome, rows):
    return {
        trail: {endpoint: int(np.count_nonzero(rows & path_rows & endpoint_rows))
                for endpoint, endpoint_rows in outcome.items()}
        for trail, path_rows in path.items()
    }


def _terminal_table(cells):
    return {
        "no_confirmed_turn": {"same": cells[0], "opposite": cells[1]},
        "confirmed_turn": {"same": cells[2], "opposite": cells[3]},
    }


def _return_fraction(cells):
    mass = cells[2] + cells[3]
    return float(cells[2] / mass) if mass else None


def _primary(issue, hit, flipped, event_ids):
    # A known opposite endpoint after a continuous no-turn interval violates
    # the archived two-state transition definition.
    _need(not np.any(~hit & flipped), "CONTINUOUS_NO_TURN_CANNOT_FLIP")
    cells = 2 * hit.astype(np.int8) + flipped
    counts = np.bincount(cells, minlength=4)
    _, blocks, counts_per_block = np.unique(issue // LEAD_NS, return_inverse=True, return_counts=True)
    weighted = np.bincount(cells, weights=1.0 / counts_per_block[blocks], minlength=4)
    returned = np.unique(event_ids[hit & ~flipped])
    opposite = np.unique(event_ids[hit & flipped])
    both = len(np.intersect1d(returned, opposite, assume_unique=True))
    return {
        "rows": len(issue),
        "counts": _terminal_table(counts.tolist()),
        "return_fraction_among_confirmed_turns": _return_fraction(counts),
        "equal_utc_four_hour_issue_blocks": {
            "blocks": len(counts_per_block),
            "cell_fractions": _terminal_table((weighted / len(counts_per_block)).tolist()) if len(counts_per_block) else None,
            "return_fraction_among_confirmed_turns": _return_fraction(weighted),
        },
        "unique_first_event_ids": {
            "any": len(returned) + len(opposite) - both,
            "same_endpoint_side": len(returned),
            "opposite_endpoint_side": len(opposite),
            "in_both_cells": both,
        },
    }


def _section(issue, event, take, side_masks, path, outcome, scopes, continuous, hit, start_up):
    issue = issue[take]
    mode, observed, event_ns, event_ids = (values[take] for values in event)
    hit, continuous = hit[take], continuous[take]
    active, quiet, side_known, terminal_up = (mask[take] for mask in side_masks)
    turn_known = mode & (hit | continuous)
    flipped = terminal_up != start_up[take]
    primary_mask = mode & continuous & side_known
    scope_masks = {key: rows[take] for key, rows in scopes.items()}
    path_view = {name: rows[take] for name, rows in path.items()}
    outcome_view = {name: rows[take] for name, rows in outcome.items()}
    cross_tabs = {name: _cross_tab(path_view, outcome_view, rows) for name, rows in scope_masks.items()}
    _need(all(sum(sum(row.values()) for row in cross_tabs[name].values()) == int(rows.sum())
              for name, rows in scope_masks.items()), "EXACT_OBSERVED_PARTITION")
    primary = {}
    for name in ("all", "DOWN", "UP"):
        keep = scope_masks[name] & primary_mask
        primary[name] = _primary(issue[keep], hit[keep], flipped[keep], event_ids[keep])

    events = turn.existing._Events(issue, observed, event_ns, event_ids)
    support = turn._support(len(issue), int(turn_known.sum()), int(hit.sum()))
    support.update(unknown_issue_mode_count=int((~mode).sum()), right_censored_count=int((mode & ~turn_known).sum()))
    by_start = {}
    for name in ("DOWN", "UP"):
        rows = scope_masks[name]
        by_start[name] = turn._support(int(rows.sum()), int((rows & turn_known).sum()), int((rows & hit).sum()))
    return {
        "archived_marginals": {
            "side": side._support((active, quiet, side_known, terminal_up), slice(None)),
            "first_turn": support,
            "first_turn_by_start": by_start,
            "first_turn_event_universe": events.eligible(hit),
            "quiet": turn._support(len(issue), int((active | quiet).sum()), int(quiet.sum())),
        },
        "observed_cross_tab": cross_tabs,
        "primary": primary,
    }


def analyze(labels, month_index):
    """Tally path and endpoint truth on the archived, common-mature Jan–May axis."""
    issue = _axes(labels, month_index)
    column, lead = TF_INDEX, LEAD_INDEX
    mode, observed, event_ns, event_ids, risk = turn._event_vector(labels, column, issue)
    start_up = labels["current_up"][:, column]
    _need(np.array_equal(labels["current_direction_known"][:, column], mode) and not np.any(start_up & ~mode),
          "EXACT_CURRENT_MODE")
    endpoint_rows = labels["endpoint_source_rows"][:, lead]
    present = endpoint_rows >= 0
    _need(np.all(endpoint_rows[~present] == -1) and
          np.all(endpoint_rows[present] > labels["source_rows"][present]), "EXACT_FUTURE_ENDPOINT_ROW")
    endpoint = {key: labels[key][:, column, lead] for key in STATE_FIELDS}
    _need(not np.any(endpoint["state_activity"] & ~endpoint["state_activity_known"])
          and not np.any(endpoint["state_up"] & ~endpoint["state_direction_known"])
          and not np.any((endpoint["state_activity_known"] | endpoint["state_direction_known"]) & ~present),
          "EXACT_ENDPOINT_LABEL_MASKS")
    side_masks = side._masks(endpoint, slice(None))
    active, quiet, side_known, terminal_up = side_masks

    turn_known, hit = turn._first_turn_known(issue, LEAD_NS, mode, observed, event_ns, risk)
    continuous = risk >= issue + LEAD_NS
    path = {
        "start_UNKNOWN": ~mode,
        "right_censored_without_confirmed_turn": mode & ~turn_known,
        "no_confirmed_turn": turn_known & ~hit,
        "confirmed_turn_continuous": hit & continuous,
        "confirmed_turn_then_censored": hit & ~continuous,
    }
    outcome = {
        "endpoint_absent": ~present,
        "activity_UNKNOWN": present & ~(active | quiet),
        "QUIET": quiet,
        "active_side_UNKNOWN": active & ~side_known,
        "DOWN": side_known & ~terminal_up,
        "UP": side_known & terminal_up,
    }
    scopes = {"all": np.ones(issue.shape, dtype=np.bool_), "DOWN": mode & ~start_up,
              "UP": mode & start_up, "UNKNOWN": ~mode}
    event = (mode, observed, event_ns, event_ids)

    def section(take):
        return _section(issue, event, take, side_masks, path, outcome, scopes, continuous, hit, start_up)

    return {
        "schema_version": SCHEMA, "timeframe": TIMEFRAME, "lead_minutes": LEAD_MINUTES,
        "common_maturity_minutes": int(turn.HORIZONS[-1]), "rows": len(issue),
        "pooled": section(slice(None)),
        "monthly": {name: section(month_index == index) for index, name in enumerate(later.MONTHS, 1)},
    }
