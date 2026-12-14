"""Score the three issued M15 first-turn curves against mature target rows."""

import numpy as np

from gx1.audit import native_m5_turn_quiet_readout_score_v1 as score
from gx1.contracts import market_state_native_m5_targets_v1 as targets


TIMEFRAME = "M15"
TIMEFRAME_INDEX = score.TIMEFRAMES.index(TIMEFRAME)
NATIVE_LEAD = score.NATIVE_LEADS[TIMEFRAME]
NATIVE_INDEX = score.HORIZONS.index(NATIVE_LEAD)
ISSUED_KEYS = {"timeframe", "arms", "horizons_minutes", "issue_ns", "source_rows",
               "direction_known", "current_up", "current_activity", "current_activity_known",
               "state_code", "logits"}
TARGET_KEYS = ("source_rows", "issue_direction_known", *score.prior.CURRENT_KEYS,
               "first_event_observed", "first_event_time_ns", "first_event_source_rows",
               "first_event_id", "risk_known_through_ns")


def _need(ok, field):
    if not ok:
        raise ValueError("PROSPECTIVE_TURN_SCORE_" + field)


def _join(labels, issued):
    issue = labels["issue_ns"]
    _need(isinstance(issue, np.ndarray) and issue.dtype == np.int64 and issue.ndim == 1
          and len(issue) > 0 and issue[0] > 0 and np.all(issue[1:] > issue[:-1])
          and np.all(issue % targets.TICK_NS == 0)
          and issue[-1] <= np.iinfo(np.int64).max - score.LEADS_NS[-1], "EXACT_TARGET_ISSUE_AXIS")
    for key in TARGET_KEYS:
        score.existing._array(labels, key, targets._direction_path_shape(key, len(issue)),
                              targets.DIRECTION_PATH_ARRAY_DTYPES[key])

    source = labels["source_rows"]
    mode = labels["issue_direction_known"][:, TIMEFRAME_INDEX]
    up = labels["current_up"][:, TIMEFRAME_INDEX]
    _need(source[0] >= 0 and np.all(source[1:] > source[:-1])
          and np.array_equal(mode, labels["current_direction_known"][:, TIMEFRAME_INDEX])
          and not np.any(up & ~mode), "EXACT_TARGET_SOURCE_AND_MODE")

    _need(set(issued) == ISSUED_KEYS and issued["timeframe"] == TIMEFRAME
          and tuple(issued["arms"]) == score.ARMS
          and tuple(issued["horizons_minutes"]) == score.HORIZONS, "EXACT_FORECAST_AXES")
    state_code = score.prior.own_state(labels, TIMEFRAME_INDEX)
    for key, expected in (("issue_ns", issue), ("source_rows", source),
                          ("direction_known", mode), ("current_up", up),
                          ("current_activity", labels["current_activity"][:, TIMEFRAME_INDEX]),
                          ("current_activity_known", labels["current_activity_known"][:, TIMEFRAME_INDEX]),
                          ("state_code", state_code)):
        values = score.existing._array(issued, key, expected.shape, expected.dtype)
        _need(np.array_equal(values, expected), "ISSUE_JOIN:" + key)
    logits = score.existing._array(issued, "logits", (len(score.ARMS), len(issue), len(score.HORIZONS)),
                                   np.float64)
    return issue, mode, up, logits


def _attach_event_capture(native, events, hits, negatives, native_logits):
    native["event_universe"] = events.eligible(hits)
    eligible = native["event_universe"]["unique_eligible_event_count"]
    negative_count = int(np.count_nonzero(negatives))
    for arm, curve in native_logits.items():
        capture = events.capture(hits, negatives, curve, eligible)
        capture["false_alert_rate_known_windows"] = (
            capture["false_alert_known_windows"] / negative_count if negative_count else None
        )
        native["arms"][arm]["event_capture"] = capture


def score_issued(labels, issued):
    """Score F64 cumulative logits in arm, issue, horizon order.

    An issue with UNKNOWN start direction has NaN for every arm and lead.
    The issued activity, observation mask and canonical state code must match
    the current state at the exact issue, independently of the known side.
    The caller authenticates the immutable issue batch, its time of publication,
    and the identity, disjointness and maturity of the admitted target rows.
    """
    report, _ = _score_issued(labels, issued, retain_rank_witness=False)
    return report


def _score_issued(labels, issued, *, retain_rank_witness):
    issue, mode, up, logits = _join(labels, issued)
    _, observed, event, ids, through = score._event_vector(labels, TIMEFRAME_INDEX, issue)
    totals = score._empty_totals()
    for start in range(0, len(issue), score.prior.CHUNK):
        rows = slice(start, min(start + score.prior.CHUNK, len(issue)))
        chunk, has_mode = logits[:, rows], mode[rows]
        curves = chunk[:, has_mode]
        _need(np.isfinite(curves).all(), "FINITE_KNOWN_CURVES")
        _need(np.all(curves[..., 1:] >= curves[..., :-1]), "MONOTONE_KNOWN_CURVES")
        _need(np.isnan(chunk[:, ~has_mode]).all(), "NO_UNKNOWN_CURVES")
        known, hit = score._first_turn_known(issue[rows, None], score.LEADS_NS, has_mode[:, None],
                                            observed[rows, None], event[rows, None], through[rows, None])
        score._add_support(totals, known, hit)
        for index, arm_logits in enumerate(chunk):
            score._add_scores(totals, index, arm_logits, known, hit)

    unknown = int(np.count_nonzero(~mode))
    result = score._proper_report(totals, len(issue), unknown_issue=unknown)
    native_logits = {arm: logits[i, :, NATIVE_INDEX] for i, arm in enumerate(score.ARMS)}
    known, hit = score._first_turn_known(issue, score.LEADS_NS[NATIVE_INDEX], mode, observed, event, through)
    native = score._rank_report(native_logits, known, hit, result["by_lead_minutes"][str(NATIVE_LEAD)])
    native["support"].update(unknown_issue_mode_count=unknown,
                             right_censored_count=int(np.count_nonzero(mode & ~known)))

    events = score.existing._Events(issue, observed, event, ids)
    _attach_event_capture(native, events, known & hit, known & ~hit, native_logits)
    native["by_issue_mode"] = {
        name: score._rank_report({arm: curve[use] for arm, curve in native_logits.items()}, known[use], hit[use])
        for name, use in (("DOWN", mode & ~up), ("UP", mode & up))
    }
    result["native_query"] = native
    rank_witness = None
    if retain_rank_witness:
        witness_hits = hit[known]
        rank_witness = {
            "issue_ns": issue[known].tolist(),
            "source_rows": issued["source_rows"][known].tolist(),
            "start_up": up[known].tolist(),
            "hit": witness_hits.tolist(),
            "event_ids": [
                event_id.decode("ascii") if occurred else "" for event_id, occurred in zip(ids[known], witness_hits)
            ],
            "event_ns": np.where(witness_hits, event[known], -1).tolist(),
            "logits": {arm: values[known].tolist() for arm, values in native_logits.items()},
        }
    return result, rank_witness
