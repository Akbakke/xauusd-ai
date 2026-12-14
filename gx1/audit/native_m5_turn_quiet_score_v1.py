"""Bounded scoring of frozen full-day first-turn and QUIET probabilities."""

import hashlib
import math

import numpy as np

from gx1.audit.native_m5_turn_quiet_reference_v1 import own_state
from gx1.contracts.market_state_native_m5_targets_v1 import (
    DIRECTION_PATH_STATE_HORIZONS,
    DYNAMIC_TRANSITION_HORIZONS,
    TIMEFRAMES,
)

ACTIVITY_KEY = "direction_path_activity_logit"
HAZARD_KEY = "direction_path_first_turn_hazard_logit"
ARMS = ("model", "archived_prior", "prefix_prior", "own_state")
HORIZONS = DIRECTION_PATH_STATE_HORIZONS
NATIVE_LEADS = dict(zip(TIMEFRAMES, DYNAMIC_TRANSITION_HORIZONS))
SCHEMA = "gx1_native_m5_first_turn_quiet_june_score_v1"
MINUTE_NS = 60_000_000_000


def _require(ok, field):
    if not ok:
        raise ValueError("TURN_QUIET_SCORE_" + field)


def _array(values, name, shape, dtype):
    array = values[name]
    _require(isinstance(array, np.ndarray) and array.shape == shape
             and array.dtype == np.dtype(dtype), "HEADER:" + name)
    return array


def _logits(values, name, shape, *, whole_rows=False):
    array = np.asarray(values[name])
    _require(array.shape == shape and array.dtype in (np.float32, np.float64), "LOGIT_HEADER:" + name)
    if whole_rows:
        finite = all(np.isfinite(array[:, tf]).all() for tf in range(len(TIMEFRAMES)))
    else:
        finite = np.isfinite(array).all()
    _require(finite, "FINITE_LOGITS:" + name)
    return array


def _rank(z, y):
    """Mann–Whitney and noninterpolated AP in both directions, with exact ties."""
    n = len(y)
    positive = int(y.sum())
    negative = n - positive
    if not positive or not negative:
        return None, None, None
    order = np.argsort(z, kind="stable")
    ordered = z[order]
    starts = np.r_[0, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1]
    ends = np.r_[starts[1:], n]
    ups = np.add.reduceat(y[order].astype(np.int64), starts)
    downs = ends - starts - ups
    rank_sum = float(np.dot(ups, (starts.astype(np.float64) + 1.0 + ends) / 2.0))
    auc = (rank_sum - positive * (positive + 1) / 2.0) / (positive * negative)
    ap_positive = float(np.dot(ups, np.cumsum(ups[::-1])[::-1] / (n - starts)) / positive)
    ap_negative = float(np.dot(downs, np.cumsum(downs) / ends) / negative)
    return auc, ap_positive, ap_negative


def _binary(z, y):
    count = len(y)
    probability = np.exp(-np.logaddexp(0.0, -z))
    nll = float(np.logaddexp(0.0, np.where(y, -z, z)).sum()) if count else None
    brier = float(np.square(probability - y).sum()) if count else None
    auc, ap_positive, ap_negative = _rank(z, y)
    # Match the archived scorer's unique argmax over the two F64 probabilities.
    negative = 1.0 - probability
    predicted = np.where(probability > negative, 1, np.where(probability < negative, 0, 2))
    confusion = np.bincount(3 * y + predicted, minlength=6).reshape(2, 3)
    return {
        "NLL_sum": nll, "Brier_sum": brier,
        "NLL": nll / count if count else None,
        "Brier": brier / count if count else None,
        "AUC": auc, "positive_AP": ap_positive, "negative_AP": ap_negative,
        "confusion_true_by_prediction_with_unresolved": confusion.tolist(),
    }


class _Events:
    """Index each reachable confirmation once per TF, then reuse it at every lead."""

    def __init__(self, issue, observed, event_times, event_ids):
        self.issue = issue
        self.ids, first, inverse = np.unique(event_ids[observed], return_index=True, return_inverse=True)
        self.time = event_times[observed][first]
        _require(np.array_equal(self.time[inverse], event_times[observed]), "EVENT_ID_CLOCK")
        self.index = np.full(len(issue), -1, dtype=np.int64)
        self.index[observed] = inverse

    def eligible(self, hits):
        eligible = np.bincount(self.index[hits], minlength=len(self.ids)) > 0
        return {
            "unique_eligible_event_count": int(eligible.sum()),
            "unique_event_ids_sha256": hashlib.sha256(b"\n".join(self.ids[eligible])).hexdigest(),
        }

    def capture(self, hits, negatives, score, eligible):
        alert = score > 0.0
        alerted = hits & alert
        first_issue = np.full(len(self.ids), np.iinfo(np.int64).max, dtype=np.int64)
        np.minimum.at(first_issue, self.index[alerted], self.issue[alerted])
        captured = first_issue != np.iinfo(np.int64).max
        lead = (self.time[captured] - first_issue[captured]) / MINUTE_NS
        count = len(lead)
        return {
            "unique_captured_event_count": count,
            "unique_missed_event_count": eligible - count,
            "false_alert_known_windows": int(np.count_nonzero(negatives & alert)),
            "first_alert_lead_minutes": {
                "count": count, "mean": float(lead.mean()) if count else None,
                "minimum": float(lead.min()) if count else None,
                "maximum": float(lead.max()) if count else None,
            },
        }


def _score_arms(scores, known, positive):
    y = positive[known]
    support = {
        "known_count": len(y), "unknown_count": len(known) - len(y),
        "positive_count": int(y.sum()), "negative_count": int((~y).sum()),
    }
    return {"support": support, "arms": {arm: _binary(scores[arm][known], y) for arm in ARMS}}


def _pool(rows):
    known = sum(row["support"]["known_count"] for row in rows)
    support = {field: sum(row["support"][field] for row in rows) for field in rows[0]["support"]}
    arms = {}
    for arm in ARMS:
        nll = math.fsum(row["arms"][arm]["NLL_sum"] or 0.0 for row in rows)
        brier = math.fsum(row["arms"][arm]["Brier_sum"] or 0.0 for row in rows)
        arms[arm] = {
            "NLL_sum": nll if known else None, "Brier_sum": brier if known else None,
            "NLL": nll / known if known else None, "Brier": brier / known if known else None,
        }
    gains = {arm: {metric: arms[arm][metric] - arms["model"][metric] if known else None
                   for metric in ("NLL", "Brier")} for arm in ARMS if arm != "model"}
    return {"support": support, "arms": arms, "model_gain_vs_reference": gains}


def _score_tf(tf_index, issue, cutoff_ns, truth, model, prior, reference, states):
    mode_known = truth["issue_direction_known"][:, tf_index]
    event_observed = truth["first_event_observed"][:, tf_index]
    event_time = truth["first_event_time_ns"][:, tf_index]
    event_ids = truth["first_event_id"][:, tf_index]
    through = truth["risk_known_through_ns"][:, tf_index]
    _require(np.all(through[mode_known] >= issue[mode_known])
             and np.all(through[mode_known] <= issue[mode_known] + HORIZONS[-1] * MINUTE_NS)
             and np.all(through[mode_known] < cutoff_ns)
             and np.all(through[~mode_known] == -1)
             and np.all(event_time[~event_observed] == -1)
             and np.all(event_ids[~event_observed] == b"")
             and np.all(event_ids[event_observed] != b"")
             and np.all(~event_observed | (mode_known & (event_time > issue) & (event_time <= through)
                                           & (event_time < cutoff_ns)))
             and np.all((event_time[event_observed] - issue[event_observed]) % (HORIZONS[0] * MINUTE_NS) == 0),
             "EVENT_RISK_CLOCK")
    events = _Events(issue, event_observed, event_time, event_ids)
    survival = {arm: np.zeros(len(issue), dtype=np.float64) for arm in ARMS}
    cumulative = {arm: np.full(len(issue), -np.inf, dtype=np.float64) for arm in ARMS}
    per_lead = {}
    by_mode = {}
    native = NATIVE_LEADS[TIMEFRAMES[tf_index]]
    for i, lead in enumerate(HORIZONS):
        hz = {
            "model": model[HAZARD_KEY][:, tf_index, i].astype(np.float64),
            "archived_prior": prior[HAZARD_KEY][tf_index, i],
            "prefix_prior": reference["turn_hazard"]["global"][tf_index, i],
            "own_state": reference["turn_hazard"]["by_state"][tf_index, states, i],
        }
        turn = {}
        for arm, hazard in hz.items():
            cumulative[arm] = np.logaddexp(cumulative[arm], survival[arm] - np.logaddexp(0.0, -hazard))
            survival[arm] -= np.logaddexp(0.0, hazard)
            turn[arm] = cumulative[arm] - survival[arm]
        quiet = {
            "model": -model[ACTIVITY_KEY][:, tf_index, i].astype(np.float64),
            "archived_prior": np.broadcast_to(-prior[ACTIVITY_KEY][tf_index, i], issue.shape),
            "prefix_prior": np.broadcast_to(reference["quiet"]["global"][tf_index, i], issue.shape),
            "own_state": reference["quiet"]["by_state"][tf_index, states, i],
        }
        endpoint = issue + lead * MINUTE_NS
        mature = endpoint < cutoff_ns
        seen = event_observed & (event_time <= endpoint)
        known = mature & mode_known & (seen | (through >= endpoint))
        hits = known & seen
        negatives = known & ~seen
        known_activity = truth["state_activity_known"][:, tf_index, i]
        _require(not np.any(known_activity & ~mature), "IMMATURE_ACTIVITY_LABEL")
        quiet_truth = ~truth["state_activity"][:, tf_index, i]
        turn_result = _score_arms(turn, known, seen)
        turn_result["support"].update(
            immature_count=int((~mature).sum()),
            unknown_issue_mode_count=int(np.count_nonzero(mature & ~mode_known)),
            right_censored_count=int(np.count_nonzero(mature & mode_known & ~known)),
        )
        turn_result["event_universe"] = events.eligible(hits)
        eligible = turn_result["event_universe"]["unique_eligible_event_count"]
        for arm in ARMS:
            turn_result["arms"][arm]["event_capture"] = events.capture(hits, negatives, turn[arm], eligible)
        per_lead[str(lead)] = {"first_turn": turn_result, "QUIET": _score_arms(quiet, known_activity, quiet_truth)}
        if lead == native:
            up = truth["current_up"][:, tf_index]
            for name, selection in (("DOWN", mode_known & ~up), ("UP", mode_known & up)):
                by_mode[name] = {
                    "issue_count": int(selection.sum()),
                    "first_turn": _score_arms({arm: z[selection] for arm, z in turn.items()},
                                              known[selection], seen[selection]),
                    "QUIET": _score_arms({arm: z[selection] for arm, z in quiet.items()},
                                         known_activity[selection], quiet_truth[selection]),
                }
    return {
        "native_query_minutes": native, "native_query_issue_mode": by_mode,
        "per_lead": per_lead,
        "pooled288": {head: _pool([lead[head] for lead in per_lead.values()]) for head in ("first_turn", "QUIET")},
    }


def score_june(targets: dict, prediction: dict, archived_prior: dict, reference: dict, cutoff_ns: int) -> dict:
    """Score four probability arms on the identical causal June target masks."""
    issue = targets["issue_ns"]
    _require(isinstance(issue, np.ndarray) and issue.dtype == np.int64 and issue.ndim == 1
             and len(issue) > 0 and issue[0] >= 0 and np.all(issue[1:] > issue[:-1])
             and type(cutoff_ns) is int and issue[-1] < cutoff_ns
             and issue[-1] <= np.iinfo(np.int64).max - HORIZONS[-1] * MINUTE_NS, "ISSUE_CUTOFF")
    source_rows = _array(targets, "source_rows", issue.shape, np.int64)
    _require(source_rows[0] >= 0 and np.all(source_rows[1:] > source_rows[:-1]), "SOURCE_ROWS")
    for key, axis in (("issue_ns", issue), ("source_rows", source_rows)):
        if key in prediction:
            _require(np.array_equal(_array(prediction, key, issue.shape, np.int64), axis),
                     "PREDICTION_AXIS:" + key)
    grid_shape = (len(TIMEFRAMES), len(HORIZONS))
    rows_tf = (len(issue), len(TIMEFRAMES))
    surface = (len(issue), *grid_shape)
    model = {key: _logits(prediction, key, surface, whole_rows=True) for key in (ACTIVITY_KEY, HAZARD_KEY)}
    prior = {key: _logits(archived_prior, key, grid_shape).astype(np.float64)
             for key in (ACTIVITY_KEY, HAZARD_KEY)}
    _require(tuple(reference["timeframes"]) == tuple(TIMEFRAMES)
             and tuple(reference["horizons_minutes"]) == tuple(HORIZONS)
             and tuple(reference["state_axis"]) == ("UNKNOWN", "QUIET", "ACTIVE_SIDE_UNKNOWN", "DOWN", "UP"),
             "REFERENCE_AXES")
    conditioned = {}
    for head in ("turn_hazard", "quiet"):
        table = reference[head]
        conditioned[head] = {
            "global": _logits(table["global"], "logit", grid_shape).astype(np.float64),
            "by_state": _logits(table["by_state"], "logit", (len(TIMEFRAMES), 5, len(HORIZONS))).astype(np.float64),
        }
    for key in ("current_activity", "current_activity_known", "current_direction_known", "current_up",
                "issue_direction_known", "first_event_observed"):
        _array(targets, key, rows_tf, np.bool_)
    for key in ("first_event_time_ns", "risk_known_through_ns"):
        _array(targets, key, rows_tf, np.int64)
    _array(targets, "first_event_id", rows_tf, "S64")
    for key in ("state_activity", "state_activity_known"):
        _array(targets, key, surface, np.bool_)
    _require(np.array_equal(targets["current_direction_known"], targets["issue_direction_known"])
             and not np.any(targets["current_up"] & ~targets["current_direction_known"])
             and not np.any(targets["current_activity"] & ~targets["current_activity_known"])
             and not np.any(targets["state_activity"] & ~targets["state_activity_known"]), "KNOWN_MASKS")
    return {
        "schema_version": SCHEMA, "rows": len(issue), "cutoff_ns": cutoff_ns,
        "timeframes": list(TIMEFRAMES), "horizons_minutes": list(HORIZONS),
        "class_order": {"first_turn": ["NO_TURN", "TURN"], "QUIET": ["ACTIVE", "QUIET"]},
        "first_alert_rule": "first_chronological_eligible_CDF_above_half",
        "event_universe": "reachable_known_positive_confirmation_IDs_per_TF_and_lead",
        "false_alert_unit": "overlapping_known_negative_issue_windows",
        "pooled288_rule": "sum_of_proper_score_numerators_and_counts_no_pooled_rank_or_event_count",
        "per_tf": {tf: _score_tf(j, issue, cutoff_ns, targets, model, prior, conditioned, own_state(targets, j))
                   for j, tf in enumerate(TIMEFRAMES)},
        "native_forwards": 0, "model_fits": 0, "test_data_used": False,
    }
