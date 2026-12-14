"""Causal reference and tilted readout scores on exact full-day target masks."""

import numpy as np

from gx1.audit import native_m5_turn_quiet_readout_loss_v1 as loss
from gx1.audit import native_m5_turn_quiet_reference_v1 as prior
from gx1.audit import native_m5_turn_quiet_score_v1 as existing
from gx1.contracts import market_state_native_m5_targets_v1 as targets


ARMS = ("prefix_prior", "own_state", "candidate")
SCORE_KEYS = (
    "issue_ns", "source_rows", "endpoint_source_rows", *prior.CURRENT_KEYS,
    "state_activity", "state_activity_known", "issue_direction_known", "risk_known_through_ns",
    "first_event_observed", "first_event_time_ns", "first_event_source_rows", "first_event_id",
)
HORIZONS = tuple(prior.HORIZONS)
TIMEFRAMES = tuple(prior.TIMEFRAMES)
NATIVE_LEADS = existing.NATIVE_LEADS
LEADS_NS = np.asarray(HORIZONS, dtype=np.int64) * prior.MINUTE_NS
QUIET_ANCHORS_MINUTES = loss.QUIET_ANCHORS_MINUTES


def _need(ok, field):
    if not ok:
        raise ValueError("TURN_QUIET_READOUT_SCORE_" + field)


def _reference_tables(reference):
    _need(tuple(reference["timeframes"]) == TIMEFRAMES and tuple(reference["horizons_minutes"]) == HORIZONS
          and tuple(reference["state_axis"]) == prior.STATE_AXIS, "EXACT_FROZEN_REFERENCE_AXES")
    shape = (len(TIMEFRAMES), len(HORIZONS))
    tables = {}
    for key in ("turn_hazard", "quiet"):
        head = reference[key]
        global_z = existing._logits(head["global"], "logit", shape).astype(np.float64)
        states = existing._logits(head["by_state"], "logit",
                                  (shape[0], len(prior.STATE_AXIS), shape[1])).astype(np.float64)
        tables[key] = global_z, states
    return tables


def _inputs(labels, reference, eta):
    issue = labels["issue_ns"]
    _need(isinstance(issue, np.ndarray) and issue.dtype == np.int64 and issue.ndim == 1
          and len(issue) > 0 and issue[0] > 0 and np.all(np.diff(issue) > 0)
          and np.all(issue % prior.TICK_NS == 0)
          and issue[-1] <= np.iinfo(np.int64).max - LEADS_NS[-1], "EXACT_ISSUE_AXIS")
    axis = reference["fit_axis"]
    _need(axis["last_target_maturity_ns"] < axis["fit_cutoff_ns"] <= issue[0],
          "FROZEN_REFERENCE_STRICTLY_BEFORE_SCORE")
    for key in SCORE_KEYS:
        existing._array(labels, key, targets._direction_path_shape(key, len(issue)),
                        targets.DIRECTION_PATH_ARRAY_DTYPES[key])
    source = labels["source_rows"]
    _need(source[0] >= 0 and np.all(np.diff(source) > 0)
          and np.array_equal(labels["issue_direction_known"], labels["current_direction_known"]),
          "EXACT_SOURCE_AND_ISSUE_MODE_AXES")
    _need(set(eta) == {"turn_hazard", "quiet"}, "EXACT_RESIDUAL_HEADS")
    for head in eta:
        z = existing._array(eta, head, (len(issue), len(TIMEFRAMES)), np.float64)
        _need(np.isfinite(z).all(), "FINITE_RESIDUAL:" + head)
    return issue, _reference_tables(reference)


def _empty_totals():
    width = len(HORIZONS)
    return {
        "known": np.zeros(width, dtype=np.int64),
        "positive": np.zeros(width, dtype=np.int64),
        "nll": np.zeros((len(ARMS), width), dtype=np.float64),
        "brier": np.zeros((len(ARMS), width), dtype=np.float64),
    }


def _add_support(totals, known, positive):
    totals["known"] += np.count_nonzero(known, axis=0)
    totals["positive"] += np.count_nonzero(known & positive, axis=0)


def _add_scores(totals, arm, z, known, positive):
    values = np.where(known, z, 0.0)
    nll = np.logaddexp(0.0, np.where(positive, -values, values))
    p = np.exp(-np.logaddexp(0.0, -values))
    brier = np.square(p - positive)
    totals["nll"][arm] += np.sum(nll, axis=0, where=known)
    totals["brier"][arm] += np.sum(brier, axis=0, where=known)


def _proper(known, nll, brier):
    nn, bb = float(nll), float(brier)
    _need(np.isfinite([nn, bb]).all(), "FINITE_PROPER_SCORE_SUMS")
    return {"NLL_sum": nn if known else None, "Brier_sum": bb if known else None,
            "NLL": nn / known if known else None, "Brier": bb / known if known else None}


def _support(rows, known, positive):
    return {"known_count": known, "unknown_count": rows - known,
            "positive_count": positive, "negative_count": known - positive}


def _proper_report(totals, rows, *, unknown_issue=None):
    per_lead = {}
    for i, lead in enumerate(HORIZONS):
        known, positive = (int(totals[key][i]) for key in ("known", "positive"))
        support = _support(rows, known, positive)
        if unknown_issue is not None:
            support.update(unknown_issue_mode_count=unknown_issue, right_censored_count=rows - known - unknown_issue)
        arms = {arm: _proper(known, totals["nll"][a, i], totals["brier"][a, i])
                for a, arm in enumerate(ARMS)}
        per_lead[str(lead)] = {"support": support, "arms": arms}
    known, positive = (int(totals[key].sum()) for key in ("known", "positive"))
    support = {key: sum(item["support"][key] for item in per_lead.values())
               for key in next(iter(per_lead.values()))["support"]}
    _need(support == {**support, **_support(rows * len(HORIZONS), known, positive)}, "EXACT_POOLED_SUPPORT")
    pooled = {arm: _proper(known, totals["nll"][a].sum(), totals["brier"][a].sum())
              for a, arm in enumerate(ARMS)}
    gains = {ref: {key: pooled[ref][key] - pooled["candidate"][key] if known else None
                   for key in ("NLL", "Brier")} for ref in ARMS[:-1]}
    return {"by_lead_minutes": per_lead,
            "pooled": {"support": support, "arms": pooled, "candidate_gain_vs_reference": gains}}


def _rank_report(predictions, known, positive, expected=None):
    y = positive[known]
    result = {"support": _support(len(known), len(y), int(y.sum())),
              "arms": {arm: existing._binary(z[known], y) for arm, z in predictions.items()}}
    if expected is not None:
        _need(all(result["support"][k] == expected["support"][k] for k in result["support"]),
              "EXACT_RANK_SUPPORT")
        for arm in ARMS:
            score, proper = result["arms"][arm], expected["arms"][arm]
            _need(all((score[k] is proper[k] is None) or
                      (score[k] is not None and proper[k] is not None and
                       np.isclose(score[k], proper[k], rtol=1e-12, atol=1e-12)) for k in ("NLL_sum", "Brier_sum")),
                  "EXACT_NATIVE_RANK_PROPER_SCORE")
    return result


def _event_vector(labels, tf, issue):
    known = labels["issue_direction_known"][:, tf]
    observed = labels["first_event_observed"][:, tf]
    event = labels["first_event_time_ns"][:, tf]
    event_rows = labels["first_event_source_rows"][:, tf]
    ids = labels["first_event_id"][:, tf]
    through = labels["risk_known_through_ns"][:, tf]
    _need(np.all(through[known] >= issue[known]) and np.all(through[known] <= issue[known] + LEADS_NS[-1])
          and np.all(through[~known] == -1) and not np.any(observed & ~known)
          and np.all(event[observed] > issue[observed]) and np.all(event[observed] <= through[observed])
          and np.all((event[observed] - issue[observed]) % prior.TICK_NS == 0)
          and np.all(event_rows[observed] > labels["source_rows"][observed])
          and np.all(event[~observed] == -1) and np.all(event_rows[~observed] == -1)
          and np.all(ids[~observed] == b"") and np.all(ids[observed] != b""), "EXACT_COMPACT_RISK_AND_EVENT")
    return known, observed, event, ids, through


def _first_turn_known(issue, endpoint, mode, observed, event, through):
    end = issue + endpoint
    hit = observed & (event <= end)
    known = mode & (hit | (through >= end))
    return known, hit


def _score_tf(labels, issue, tables, eta, j, tf):
    mode, observed, event, ids, through = _event_vector(labels, j, issue)
    states = prior.own_state(labels, j)
    width = len(HORIZONS)
    native_lead = NATIVE_LEADS[tf]
    native = HORIZONS.index(native_lead)
    anchors = np.asarray([HORIZONS.index(lead) for lead in QUIET_ANCHORS_MINUTES], dtype=np.intp)
    n = len(issue)
    turns, quiets = _empty_totals(), _empty_totals()
    native_z = {arm: np.empty(n, dtype=np.float64) for arm in ARMS}
    anchor_z = {arm: np.empty((n, len(anchors)), dtype=np.float64) for arm in ARMS}
    global_hazard, state_hazard = (table[j] for table in tables["turn_hazard"])
    global_quiet, state_quiet = (table[j] for table in tables["quiet"])
    global_curve = loss.turn_curve_logits(np.zeros(1, dtype=np.float64), np.zeros(1, dtype=np.int8),
                                         np.broadcast_to(global_hazard, (len(prior.STATE_AXIS), width)))
    for start in range(0, n, prior.CHUNK):
        rows = slice(start, min(start + prior.CHUNK, n))
        issue_chunk, code = issue[rows], states[rows]
        turn_known, hit = _first_turn_known(issue_chunk[:, None], LEADS_NS, mode[rows, None], observed[rows, None],
                                            event[rows, None], through[rows, None])
        quiet_known = labels["state_activity_known"][rows, j]
        active = labels["state_activity"][rows, j]
        _need(not np.any(active & ~quiet_known)
              and not np.any(quiet_known & (labels["endpoint_source_rows"][rows] < 0)), "EXACT_QUIET_MASK")
        inactive = ~active
        _add_support(turns, turn_known, hit)
        _add_support(quiets, quiet_known, inactive)
        own_quiet = state_quiet[code]
        for a, (arm, hazard_tilt, quiet_z) in enumerate((
            ("prefix_prior", None, np.broadcast_to(global_quiet, quiet_known.shape)),
            ("own_state", np.zeros(len(code), dtype=np.float64), own_quiet),
            ("candidate", eta["turn_hazard"][rows, j], own_quiet + eta["quiet"][rows, j, None]),
        )):
            turn_z = (np.broadcast_to(global_curve, turn_known.shape) if hazard_tilt is None
                      else loss.turn_curve_logits(hazard_tilt, code, state_hazard))
            _need(np.isfinite(quiet_z).all(), "FINITE_TILTED_QUIET_LOGITS")
            _add_scores(turns, a, turn_z, turn_known, hit)
            _add_scores(quiets, a, quiet_z, quiet_known, inactive)
            native_z[arm][rows] = turn_z[:, native]
            anchor_z[arm][rows] = quiet_z[:, anchors]

    turn = _proper_report(turns, n, unknown_issue=int((~mode).sum()))
    quiet = _proper_report(quiets, n)
    known, hit = _first_turn_known(issue, LEADS_NS[native], mode, observed, event, through)
    ranked_turn = _rank_report(native_z, known, hit, turn["by_lead_minutes"][str(native_lead)])
    ranked_turn["support"].update(unknown_issue_mode_count=int((~mode).sum()),
                                   right_censored_count=int((mode & ~known).sum()))
    events = existing._Events(issue, observed, event, ids)
    hits, negatives = known & hit, known & ~hit
    ranked_turn["event_universe"] = events.eligible(hits)
    eligible = ranked_turn["event_universe"]["unique_eligible_event_count"]
    negative_n = int(negatives.sum())
    for arm in ARMS:
        report = events.capture(hits, negatives, native_z[arm], eligible)
        report["false_alert_rate_known_windows"] = report["false_alert_known_windows"] / negative_n if negative_n else None
        ranked_turn["arms"][arm]["event_capture"] = report
    up = labels["current_up"][:, j]
    rankings = {}
    for name, use in (("DOWN", mode & ~up), ("UP", mode & up)):
        rankings[name] = _rank_report({arm: z[use] for arm, z in native_z.items()}, known[use], hit[use])
    ranked_turn["by_issue_mode"] = rankings
    turn["native_query"] = ranked_turn
    anchor_scores = {}
    for i, (lead, q) in enumerate(zip(QUIET_ANCHORS_MINUTES, anchors)):
        quiet_known = labels["state_activity_known"][:, j, q]
        inactive = ~labels["state_activity"][:, j, q]
        anchor_scores[str(lead)] = _rank_report({arm: z[:, i] for arm, z in anchor_z.items()}, quiet_known,
                                                inactive, quiet["by_lead_minutes"][str(lead)])
    quiet["anchor_queries"] = anchor_scores
    quiet["native_query"] = anchor_scores[str(native_lead)]
    return {"native_query_minutes": native_lead, "first_turn": turn, "QUIET": quiet}


def score_targets(labels, reference, eta):
    """Score three frozen arms on exact, already-mature chronological issues."""
    issue, tables = _inputs(labels, reference, eta)
    return {
        "rows": len(issue), "arms": list(ARMS), "horizons_minutes": list(HORIZONS),
        "quiet_anchor_minutes": list(QUIET_ANCHORS_MINUTES),
        "pooled_rule": "Issue-times-lead proper score sums and counts, no pooled ranking or pooled alert counts.",
        "alert_rule": "CDF strictly above one half; deduplicate by certified first-event ID, retaining earliest alert.",
        "timeframes": {tf: _score_tf(labels, issue, tables, eta, j, tf) for j, tf in enumerate(TIMEFRAMES)},
        "test_data_used": False,
    }
