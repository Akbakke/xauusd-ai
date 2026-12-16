"""Frozen paired UP readout on the registered, reused June DEV rows."""

import numpy as np
from scipy.special import logit

from gx1.audit import native_m5_price_fact_centered_up_cross_scores_v1 as cross
from gx1.audit import native_m5_price_fact_centered_up_june_scores_v1 as matched
from gx1.audit.native_m5_price_fact_frozen_side_readout_work_v1 import WEEK_LENGTH, WEEK_START

ROWS = matched.ROWS
AXES = cross.AXES
LEADS, COLUMNS = matched.LEAD_MINUTES, matched.LEAD_COLUMNS
ORDINARY, PAIRWISE, SCI005, PERSISTENCE = "ordinary", "pairwise", "sci005", "persistence"
PRIOR = "train_prior"
BASELINES = (SCI005, PERSISTENCE, PRIOR)
PRIMARY_LEAD = 1440


def _need(ok, reason):
    if not ok:
        raise ValueError("PAIRWISE_UP_JUNE_SCORE_" + reason)


def _validated(packet, truth, persistence):
    _need(set(packet) == {*AXES, ORDINARY, PAIRWISE, SCI005} and set(truth) == set(cross.TRUTH_KEYS),
          "EXACT_FORECAST_AND_PRICE_TRUTH")
    issue, source = (cross._array(packet[key], (ROWS,), np.int64, "FORECAST_AXIS_HEADER") for key in AXES)
    _need(np.all((issue >= cross.june.LOWER_NS) & (issue < cross.june.UPPER_NS))
          and np.all(issue % cross.TICK_NS == 0) and np.all(issue[1:] > issue[:-1])
          and np.all(source >= 0) and np.all(source[1:] > source[:-1]), "JUNE_AXES")
    for key in AXES:
        observed = cross._array(truth[key], (ROWS,), np.int64, "TRUTH_AXIS_HEADER")
        _need(np.array_equal(packet[key], observed), "MATCHED_JUNE_AXES")
    small = (ROWS, len(LEADS))
    logits = {ORDINARY: packet[ORDINARY], PAIRWISE: packet[PAIRWISE], SCI005: packet[SCI005], PERSISTENCE: persistence}
    for values in logits.values():
        _need(np.isfinite(cross._array(values, small, np.float32, "F32_LOGITS")).all(), "FINITE_LOGITS")
    full = (ROWS, len(matched.PRICE_LEADS))
    net = cross._array(truth["net_change_bps"], full, np.float64, "PRICE_TRUTH_HEADER")[:, COLUMNS]
    known = cross._array(truth["net_price_known"], full, np.bool_, "PRICE_KNOWN_HEADER")[:, COLUMNS]
    deadline = issue[:, None] + np.asarray(LEADS, dtype=np.int64) * 60_000_000_000
    _need(np.isfinite(net[known]).all() and np.isnan(net[~known]).all()
          and not np.any(known & (deadline >= cross.june.UPPER_NS)), "PRICE_TRUTH_MATURITY_AND_MASK")
    return issue, net, known, logits


def _require_historical_replay(conditional, historical):
    def cells(panel):
        return {"pooled": panel["pooled"], **panel["per_lead"]}

    def replay_cells(panel, old_panel):
        actual, old = cells(panel), cells(old_panel)
        _need(actual.keys() == old.keys() and all(
            cell["support"] == old[lead]["support"] and all(
                cell["arms"][key] == old[lead]["arms"][key] for key in BASELINES)
            for lead, cell in actual.items()), "EXACT_POOLED_LEAD_AND_WEEK_BASELINES")

    replay_cells(conditional, historical)
    new_weeks, old_weeks = conditional["weeks"], historical["weeks"]
    _need(new_weeks.keys() == old_weeks.keys(), "EXACT_ARCHIVED_UTC_WEEKS")
    for week, panel in new_weeks.items():
        replay_cells(panel, old_weeks[week])
    actual, old = conditional["within_week_AUC"], historical["within_week_AUC"]
    _need(actual["per_lead"].keys() == old["per_lead"].keys(), "EXACT_ARCHIVED_WITHIN_WEEK_LEADS")
    for current, archived in [(actual, old), *((cell, old["per_lead"][lead]) for lead, cell in actual["per_lead"].items())]:
        _need(current["comparable_pairs"] == archived["comparable_pairs"] and all(
            current["arms"][key] == archived["arms"][key] for key in BASELINES), "EXACT_ARCHIVED_WITHIN_WEEK_RANK")


def _rank(cells):
    panel = matched._pool_conditional(cells)
    return {"comparable_pairs": panel["support"]["comparable_pairs"],
            "arms": {arm: cell["AUC"] for arm, cell in panel["arms"].items()}}


def _week_controls(weeks):
    first_week = next(iter(weeks))
    remaining = [panel for week, panel in weeks.items() if week != first_week]
    sensitivity = {"excluded_week": first_week, "weeks_remaining": len(remaining),
                   "pooled": _rank([panel["pooled"] for panel in remaining]) if remaining else None, "per_lead": {}}
    outcomes_by_lead = {}
    for lead in (str(value) for value in LEADS):
        outcomes = dict.fromkeys(("wins", "losses", "ties", "undefined"), 0)
        for panel in weeks.values():
            arms = panel["per_lead"][lead]["arms"]
            initial, candidate = arms[PERSISTENCE]["AUC"], arms[PAIRWISE]["AUC"]
            if initial is None:
                outcomes["undefined"] += 1
            elif candidate > initial:
                outcomes["wins"] += 1
            elif candidate < initial:
                outcomes["losses"] += 1
            else:
                outcomes["ties"] += 1
        outcomes_by_lead[lead] = outcomes
        sensitivity["per_lead"][lead] = _rank([panel["per_lead"][lead] for panel in remaining]) if remaining else None
    return sensitivity, outcomes_by_lead


def _same_persistence_groups(issues, net, known, logits, archived):
    days = issues.astype("datetime64[ns]").astype("datetime64[D]")
    weeks = WEEK_START + ((days - WEEK_START) // WEEK_LENGTH) * WEEK_LENGTH
    # The existing crossed scorer uses four fixed rank slots.
    arm_slots = dict(zip(cross.ARMS, (ORDINARY, PAIRWISE, SCI005, PERSISTENCE), strict=True))
    results = {}
    for column, lead in enumerate(LEADS):
        persistence = logits[PERSISTENCE][:, column]
        valid = known[:, column] & (net[:, column] != 0.0)
        rank = cross._lead_scores(net[:, column], known[:, column],
                                  {slot: logits[arm][:, column] for slot, arm in arm_slots.items()},
                                  persistence, weeks)[cross.PRIMARY_SUPPORT]
        pairs = rank["comparable_pairs"]
        result = {"comparable_pairs": pairs, "persistence_score_strata": len(np.unique(persistence[valid])),
                  "arms": {**{arm: rank["arms"][slot] for slot, arm in arm_slots.items()}, PRIOR: .5 if pairs else None}}
        if archived is not None:
            old = archived[str(lead)]
            _need(result["comparable_pairs"] == old["comparable_pairs"]
                  and result["persistence_score_strata"] == old["persistence_score_strata"]
                  and result["arms"][SCI005] == old["arms"].get(SCI005), "EXACT_ARCHIVED_EQUAL_PERSISTENCE_RANK")
        results[str(lead)] = result
    return results


def _directional_proper_scores(net, known, logits):
    report = {}
    for column, lead in enumerate(LEADS):
        out = {}
        for side, direction in (("UP", 1), ("DOWN", -1)):
            take = known[:, column] & (direction * net[:, column] > 0.0)
            n = int(np.count_nonzero(take))
            arms = {}
            for key, values in logits.items():
                signed = direction * values[take, column].astype(np.float64)
                loss = np.logaddexp(0.0, -signed)
                probability = np.exp(-loss)
                arms[key] = {"NLL": float(loss.mean()) if n else None,
                             "Brier": float(np.square(1.0 - probability).mean()) if n else None,
                             "mean_P_actual_side": float(probability.mean()) if n else None}
            out[side] = {"rows": n, "arms": arms}
        report[str(lead)] = out
    return report


def _archived_quiet(archive):
    return {
        timeframe: {scope: {**cell, "arms": {key: cell["arms"][key] for key in (SCI005, PRIOR)}}
                    for scope, cell in archive[timeframe].items()}
        for timeframe in matched.quiet.TIMEFRAMES
    }


def score(packet, truth, persistence_up_logit, *, fit_statistics, archived_june, archived_equal_persistence=None):
    """Score both compact heads and replay archived SCI005, prior and persistence exactly."""
    issues, net, known, logits = _validated(packet, truth, persistence_up_logit)
    axis_proof = {"rows": ROWS, **{key + "_sha256": cross.digest(packet[key]) for key in AXES}}
    _need(archived_june["rows"] == ROWS and tuple(archived_june["lead_minutes"]) == LEADS
          and archived_june["axis_proof"] == axis_proof and archived_june["historical_reference_replay_exact"] is True
          and archived_june["test_data_used"] is False and archived_june["reused_development_only"] is True,
          "EXACT_COMPLETED_JUNE_BASELINE")
    prior = matched._prior(fit_statistics, matched.price.UP, (len(matched.PRICE_LEADS),))
    logits[PRIOR] = np.broadcast_to(logit(prior[list(COLUMNS)]), net.shape)
    conditional = matched._conditional(truth, logits, prior)
    _require_historical_replay(conditional, archived_june["conditional_side"])
    sensitivity, week_outcomes = _week_controls(conditional["weeks"])
    equal_rank = _same_persistence_groups(issues, net, known, logits, archived_equal_persistence)
    key = str(PRIMARY_LEAD)
    primary = conditional["within_week_AUC"]["per_lead"][key]
    ranks = primary["arms"]
    return {
        "rows": ROWS, "lead_minutes": list(LEADS), "axis_proof": axis_proof,
        "primary": {"lead_minutes": PRIMARY_LEAD, "metric": "within_UTC_week_pair_weighted_AUC",
                    **primary, "support": conditional["per_lead"][key]["support"],
                    "pairwise_minus_persistence": ranks[PAIRWISE] - ranks[PERSISTENCE] if primary["comparable_pairs"] else None},
        "conditional_side": conditional, "without_first_UTC_week": sensitivity,
        "within_week_equal_persistence_score": equal_rank, "week_AUC_outcomes_vs_persistence": week_outcomes,
        "directional_proper_scores": _directional_proper_scores(net, known, logits),
        "QUIET": _archived_quiet(archived_june["QUIET"]), "QUIET_report_is_archived_baseline_only": True,
        "historical_reference_replay_exact": True,
        "historical_equal_persistence_replay_exact": archived_equal_persistence is not None,
        "fit_calls": 0, "optimizer_updates": 0, "NN_forwards": 0, "test_data_used": False, "reused_development_only": True,
    }
