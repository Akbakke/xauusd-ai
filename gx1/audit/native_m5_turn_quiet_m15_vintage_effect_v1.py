"""Factorial comparisons of two frozen M15 baseline and residual vintages."""

from math import fsum, isclose, isfinite

from gx1.audit import native_m5_turn_quiet_readout_score_v1 as score


SOURCE = "gx1/audit/native_m5_turn_quiet_m15_vintage_effect_v1.py"
SCHEMA = "gx1_native_m5_turn_quiet_m15_vintage_effect_v1"
TIMEFRAME = "M15"
HEADS = ("first_turn", "QUIET")
SCOPES = ("pooled", "native_query")
CROSSED_ARMS = tuple(f"ref_{base}_residual_{residual}"
                     for base in ("2024", "2025") for residual in ("2024", "2025"))
REFERENCE_ARMS = ("prefix_prior_2025", "own_state_2025")
ARMS = (*CROSSED_ARMS, *REFERENCE_ARMS)
METRICS = ("NLL", "Brier")
RANKS = ("AUC", "positive_AP", "negative_AP")


def _need(ok, field):
    if not ok:
        raise ValueError("TURN_QUIET_M15_VINTAGE_EFFECT_" + field)


def _effect(old_old, old_new, new_old, new_new):
    """Mean the change for each factor across both fixed levels of the other."""
    baseline = fsum((new_old - old_old, new_new - old_new)) / 2
    residual = fsum((old_new - old_old, new_new - new_old)) / 2
    interaction = fsum((new_new - new_old, -(old_new - old_old)))
    total = new_new - old_old
    _need(isclose(fsum((baseline, residual)), total, rel_tol=1e-12, abs_tol=1e-12),
          "EXACT_FACTORIAL_RECONSTRUCTION")
    return {"new_new_minus_old_old": total, "baseline_effect": baseline,
            "residual_effect": residual, "interaction": interaction}


def _support(groups):
    names = set(groups[0]["support"])
    for group in groups:
        value = group["support"]
        _need(set(value) == names and all(type(n) is int and n >= 0 for n in value.values())
              and value["known_count"] == value["positive_count"] + value["negative_count"],
              "EXACT_SHARED_SUPPORT")
        _need(set(group["arms"]) == set(ARMS), "EXACT_ARMS")
    return {name: sum(group["support"][name] for group in groups) for name in groups[0]["support"]}


def _scores(groups, arm, known, with_rank):
    values = [(group["support"]["known_count"], group["arms"][arm]) for group in groups]
    totals = []
    for metric in METRICS:
        field = metric + "_sum"
        _need(all((count == 0 and cell[field] is None)
                  or (count > 0 and cell[field] is not None and isfinite(cell[field]) and cell[field] >= 0)
                  for count, cell in values), "EXACT_PROPER_SUM:" + arm + ":" + field)
        totals.append(fsum(cell[field] for count, cell in values if count))
    result = score._proper(known, *totals)

    observed = [(count, cell.get("probability_sum")) for count, cell in values if count]
    _need(all(value is None or (isfinite(value) and 0 <= value <= count)
              for count, value in observed), "EXACT_PROBABILITY_SUM:" + arm)
    if observed and all(value is not None for _, value in observed):
        probability_total = fsum(value for _, value in observed)
        result.update(probability_sum=probability_total, mean_probability=probability_total / known)
    if with_rank:
        for metric in RANKS:
            value = values[0][1][metric]
            _need(value is None or (isfinite(value) and 0 <= value <= 1), "EXACT_NATIVE_RANK:" + metric)
            result[metric] = value
    return result


def _summarize(groups, *, with_rank=False):
    _need(bool(groups) and (not with_rank or len(groups) == 1), "EXACT_RANK_SCOPE")
    support = _support(groups)
    known = support["known_count"]
    arms = {arm: _scores(groups, arm, known, with_rank) for arm in ARMS}
    observed = support["positive_count"] / known if known else None
    if known:
        for cell in arms.values():
            if "mean_probability" in cell:
                cell["mean_probability_minus_observed"] = cell["mean_probability"] - observed
    effects = {}
    for metric in (*METRICS, "mean_probability"):
        values = [arms[arm].get(metric) for arm in CROSSED_ARMS]
        if all(value is not None for value in values):
            effects[metric] = _effect(*values)
    return {"support": support, "observed_rate": observed, "arms": arms, "effects": effects}


def _month_summary(head):
    result = {scope: _summarize([head[scope]], with_rank=scope == "native_query") for scope in SCOPES}
    by_mode = head["native_query"]["by_issue_mode"]
    _need({"UP", "DOWN"} <= set(by_mode) <= {"UP", "DOWN", "UNKNOWN"}, "START_DIRECTION_SUPPORT")
    result["native_query"]["by_issue_mode"] = {
        mode: _summarize([group], with_rank=True) for mode, group in by_mode.items()
    }
    return result


def aggregate(month_reports):
    """Compare matched months and pool proper scores by their exact known counts."""
    _need(bool(month_reports), "NONEMPTY_MONTHS")
    month_inputs = {}
    for month, report in sorted(month_reports.items()):
        frame = report["timeframes"][TIMEFRAME]
        _need(report["month"] == month and type(report["rows"]) is int and report["rows"] > 0
              and frame["native_query_minutes"] == score.NATIVE_LEADS[TIMEFRAME], "EXACT_MONTH_AND_QUERY")
        month_inputs[month] = frame

    months = {month: {head: _month_summary(frame[head]) for head in HEADS}
              for month, frame in month_inputs.items()}
    pooled = {}
    for head in HEADS:
        pooled[head] = {
            scope: _summarize([frame[head][scope] for frame in month_inputs.values()]) for scope in SCOPES
        }
    return {
        "schema_version": SCHEMA, "timeframe": TIMEFRAME, "native_query_minutes": score.NATIVE_LEADS[TIMEFRAME],
        "months": months, "pooled": pooled,
        "weighting": "Sum exact matched known-outcome counts and scores before forming cross-month means.",
        "interaction_definition": "Residual change with the 2025 baseline minus residual change with the 2024 baseline.",
        "rank_scope": "Within-month native-query ranks on the common pooled and starting-direction supports.",
        "test_data_used": False,
    }
