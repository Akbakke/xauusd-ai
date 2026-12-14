"""Rank the original frozen H4 first-turn forecast within week and start direction."""

import numpy as np

from gx1.audit import native_m5_h1_m5_later_dev_v1 as later
from gx1.audit import native_m5_turn_quiet_readout_score_v1 as turn
from gx1.audit import native_m5_turn_week_rank_v1 as week_rank


SCHEMA = "gx1_native_m5_h4_turn_week_rank_v1"
TIMEFRAME = "H4"
TF_INDEX = turn.TIMEFRAMES.index(TIMEFRAME)
LEAD_MINUTES = turn.NATIVE_LEADS[TIMEFRAME]
LEAD_INDEX = turn.HORIZONS.index(LEAD_MINUTES)
LABEL_KEYS = (
    "issue_ns", "source_rows", *turn.prior.CURRENT_KEYS, "issue_direction_known", "risk_known_through_ns",
    "first_event_observed", "first_event_time_ns", "first_event_source_rows", "first_event_id",
)
ARCHIVE_METRICS = ("AUC", "positive_AP", "negative_AP", "NLL_sum", "Brier_sum")


def _need(ok, reason):
    if not ok:
        raise ValueError("H4_TURN_WEEK_RANK_" + reason)


def _axes(labels, months, eta, reference):
    _need(isinstance(labels, dict) and set(labels) == set(LABEL_KEYS), "EXACT_ARCHIVE_LABEL_KEYS")
    issue = labels["issue_ns"]
    _need(isinstance(issue, np.ndarray) and issue.dtype == np.int64 and issue.ndim == 1 and issue.size > 0
          and issue[0] > 0 and np.all(issue % turn.prior.TICK_NS == 0)
          and np.all(issue[1:] > issue[:-1]), "EXACT_ISSUE_AXIS")
    for key in LABEL_KEYS:
        turn.existing._array(labels, key, turn.targets._direction_path_shape(key, len(issue)),
                             turn.targets.DIRECTION_PATH_ARRAY_DTYPES[key])
    source = labels["source_rows"]
    _need(source[0] >= 0 and np.all(source[1:] > source[:-1]), "EXACT_SOURCE_AXIS")
    edges = np.asarray(later.MONTH_EDGES, dtype=np.int64)
    _need(isinstance(months, np.ndarray) and months.shape == issue.shape and np.issubdtype(months.dtype, np.integer)
          and np.array_equal(np.unique(months), np.arange(1, len(later.MONTHS) + 1))
          and np.array_equal(months, np.searchsorted(edges, issue, side="right"))
          and np.all(issue < edges[months] - turn.LEADS_NS[-1]), "EXACT_COMMON_MATURE_MONTH_AXIS")
    _need(isinstance(eta, np.ndarray) and eta.dtype == np.float64 and eta.shape == issue.shape
          and np.isfinite(eta).all(), "EXACT_FINITE_H4_TURN_RESIDUAL")
    axis = reference["fit_axis"]
    _need(axis["last_target_maturity_ns"] < axis["fit_cutoff_ns"] <= issue[0], "FROZEN_REFERENCE_BEFORE_SCORE")
    return issue


def _logits(states, eta, mode, reference):
    prefix, own = (part[TF_INDEX] for part in turn._reference_tables(reference)["turn_hazard"])
    global_z = turn.loss.turn_curve_logits(np.zeros(1), np.zeros(1, dtype=np.int8),
                                          np.broadcast_to(prefix, own.shape))[0, LEAD_INDEX]
    logits = {arm: np.empty(eta.shape, dtype=np.float64) for arm in turn.ARMS}
    logits["prefix_prior"].fill(global_z)
    for first in range(0, len(eta), turn.prior.CHUNK):
        take = slice(first, first + turn.prior.CHUNK)
        logits["own_state"][take] = turn.loss.turn_curve_logits(
            np.zeros(len(states[take])), states[take], own,
        )[:, LEAD_INDEX]
        logits["candidate"][take] = turn.loss.turn_curve_logits(
            eta[take], states[take], own,
        )[:, LEAD_INDEX]
    for z in logits.values():
        z[~mode] = np.nan
    return logits


def _same(actual, expected):
    return (actual is expected is None) or (
        actual is not None and expected is not None and np.isclose(actual, expected, rtol=1e-11, atol=1e-10)
    )


def _verify_arm(actual, expected, context):
    fields = (*ARCHIVE_METRICS, "NLL", "Brier")
    _need(all(_same(actual[key], expected[key]) for key in fields)
          and actual["confusion_true_by_prediction_with_unresolved"]
          == expected["confusion_true_by_prediction_with_unresolved"], "EXACT_ARCHIVED_ARM:" + context)


def _brier_parts(z, hit, witness):
    if not len(hit):
        return dict.fromkeys(("mean_probability", "observed_fraction", "mean_bias",
                              "squared_mean_bias", "centered_error"))
    p = np.exp(-np.logaddexp(0.0, -z))
    errors = p - hit
    bias = float(errors.mean())
    centered = float(np.square(errors - bias).mean())
    _need(_same(bias ** 2 + centered, witness["Brier"]), "EXACT_BRIER_DECOMPOSITION")
    return {"mean_probability": float(p.mean()), "observed_fraction": float(hit.mean()),
            "mean_bias": bias, "squared_mean_bias": bias ** 2, "centered_error": centered}


def _scope(archived, selection, context, issue, start, turn_masks, event, logits):
    known, hit = turn_masks
    observed, event_ns, event_ids = event
    selected_mode = start[selection]
    events = turn.existing._Events(issue[selection], observed[selection], event_ns[selection], event_ids[selection])
    eligible = events.eligible(hit[selection])
    _need(eligible == archived["event_universe"], "EXACT_ARCHIVED_EVENT_UNIVERSE:" + context)
    checked = 0
    by_scope = {}
    for name, use, expected in (
        ("all", selection, archived),
        ("DOWN", selection & (start == 0), archived["by_issue_mode"]["DOWN"]),
        ("UP", selection & (start == 1), archived["by_issue_mode"]["UP"]),
    ):
        predictions = {arm: z[use] for arm, z in logits.items()}
        selected_known = known[use]
        selected_hit = hit[use]
        result = turn._rank_report(predictions, selected_known, selected_hit)
        if name == "all":
            result["support"].update(unknown_issue_mode_count=int((selected_mode == -1).sum()),
                                     right_censored_count=int(((selected_mode != -1) & ~selected_known).sum()))
        _need(result["support"] == expected["support"], "EXACT_ARCHIVED_SUPPORT:" + context + ":" + name)
        for arm in turn.ARMS:
            _verify_arm(result["arms"][arm], expected["arms"][arm], context + ":" + name + ":" + arm)
        checked += len(turn.ARMS) * len(ARCHIVE_METRICS)
        by_scope[name] = {
            arm: _brier_parts(z[selected_known], selected_hit[selected_known], expected["arms"][arm])
            for arm, z in predictions.items()
        }
    return checked, by_scope


def evaluate(labels, months, turn_eta, reference, original_later):
    """Replay and condition the frozen +240 ranks on the original common-mature issue axis."""
    issue = _axes(labels, months, turn_eta, reference)
    mode, observed, event_ns, event_ids, through = turn._event_vector(labels, TF_INDEX, issue)
    up = labels["current_up"][:, TF_INDEX]
    _need(np.array_equal(mode, labels["current_direction_known"][:, TF_INDEX])
          and not np.any(up & ~mode), "EXACT_CURRENT_DIRECTION")
    states = turn.prior.own_state(labels, TF_INDEX)
    start = np.where(mode, up.astype(np.int8), np.int8(-1))
    known, hit = turn._first_turn_known(issue, turn.LEADS_NS[LEAD_INDEX], mode, observed, event_ns, through)
    logits = _logits(states, turn_eta, mode, reference)
    _need(set(original_later["months"]) == set(later.MONTHS), "EXACT_ARCHIVED_MONTHS")
    archives = {"pooled": original_later["pooled"], **original_later["months"]}
    selections = {"pooled": np.ones(len(issue), dtype=np.bool_),
                  **{name: months == j for j, name in enumerate(later.MONTHS, 1)}}
    checked, verified, brier_parts = 0, {}, {}
    for name, section in archives.items():
        saved = section["timeframes"][TIMEFRAME]["first_turn"]["native_query"]
        result = _scope(saved, selections[name], name, issue, start, (known, hit),
                        (observed, event_ns, event_ids), logits)
        checked += result[0]
        verified[name] = saved
        brier_parts[name] = result[1]

    eligible_ids = np.where(hit, event_ids, b"")
    rank = week_rank.analyze(issue, known, hit, eligible_ids, start, logits)
    rank["objective"] = f"{TIMEFRAME} first turn within +{LEAD_MINUTES} minutes"
    return {
        "schema_version": SCHEMA, "timeframe": TIMEFRAME, "lead_minutes": LEAD_MINUTES,
        "common_maturity_minutes": int(turn.HORIZONS[-1]), "rows": len(issue),
        "archive_checks": checked,
        "archived": {"pooled": verified.pop("pooled"), "monthly": verified},
        "rank": rank, "brier_decomposition": brier_parts,
    }
