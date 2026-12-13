"""Authenticate paired feature residual offsets and score the frozen references."""

import numpy as np
from scipy.special import expit

from gx1.audit import native_m5_five_tf_probability_model_v1 as model
from gx1.audit import native_m5_h1_dynamic_linear_v1 as metrics
from gx1.audit.native_m5_h4_transfer_review_v1 import H4_NS, _score_units


TIMEFRAMES = model.TIMEFRAMES
REFERENCES = ("prior", "persistence", "newton")
INTERACTION_REFERENCES = (*REFERENCES, "warm_features")


def _require(condition, field):
    if not condition:
        raise ValueError("FIVE_TF_FEATURE_RESIDUAL_" + field)


def _fold_scope(arrays, fit_result, year):
    issue = arrays["issue_ns"]
    year = int(year)
    _require(year in model.clock.YEARS and issue.ndim == 1 and issue.dtype == np.int64
             and len(issue) > 0 and np.all(np.diff(issue) > 0) and np.all(issue % model.links.targets.TICK_NS == 0)
             and model.links._axis(2021)[0] <= issue[0] < issue[-1] < model.links._axis(2025)[1],
             "EXACT_PRETEST_M5_ISSUE_AXIS")
    for key in metrics._LABELS:
        a = arrays[key]
        _require(a.shape == (len(issue), len(TIMEFRAMES)) and a.dtype == np.bool_, "FIVE_TF_LABELS:" + key)
    for prefix in ("current", "state"):
        _require(not np.any(arrays[prefix + "_activity"] & ~arrays[prefix + "_activity_known"])
                 and not np.any(arrays[prefix + "_up"] & ~arrays[prefix + "_direction_known"]), "KNOWN_MASKS:" + prefix)
    saved = fit_result["scores"]
    _require(fit_result["test_data_used"] is saved["test_data_used"] is saved["native_training"] is False
             and saved["schema_version"] == "gx1_five_tf_residual_probability_v1"
             and saved["optimizer"] == model._optimizer_report("newton")
             and saved["state_axis"] == list(model.STATES)
             and saved["coefficient_block_order"] == model.COEFFICIENT_ORDER
             and saved["target_leads_minutes"] == model.links.LEADS
             and saved["maturity_purge_minutes"] == model.links.PURGE_NS // model.clock.MINUTE_NS
             and set(saved["folds"]) == {str(y) for y in model.clock.YEARS}, "FROZEN_NEWTON_RECIPE")
    start, stop = model.links._axis(year)
    fit_stop, score_stop = start - model.links.PURGE_NS, stop - model.links.PURGE_NS
    fit = np.flatnonzero(issue < fit_stop)
    score = np.flatnonzero((issue >= start) & (issue < score_stop))
    old = saved["folds"][str(year)]
    _require(len(fit) == old["fit_rows"] > 0 and len(score) == old["score_rows"] > 0
             and old["fit_end_exclusive_ns"] == fit_stop and old["score_start_ns"] == start
             and old["score_end_exclusive_ns"] == score_stop
             and issue[fit[-1]] + model.links.PURGE_NS < issue[score[0]]
             and issue[score[-1]] + model.links.PURGE_NS < stop
             and set(old["targets"]) == set(TIMEFRAMES), "EXACT_COMMON_FOLD_AND_MATURE_FIT")
    return fit, score, old


def _validated_newton_target(index, old, fit_masks, own_fit, fit_code):
    active, quiet, side, up = fit_masks
    support = metrics._support(fit_masks, slice(None))
    witness = old["fit"]
    _require(support == old["fit_support"] and witness["fit_rows"] == support["UP"] + support["DOWN"]
             and witness["active_direction_UP"] == support["UP"], "FROZEN_TRAIN_SUPPORT")
    activity_known = active | quiet
    if quiet.any():
        expected_activity = model._references(active[activity_known], own_fit[activity_known])[2]
    else:
        expected_activity = {"prior_probability": 1.0, "rule": "all_known_prefix_activity_active"}
    expected_side = model._references(up[side], own_fit[side])[2]
    _require(old["fit_activity_reference"] == expected_activity and old["fit_side_reference"] == expected_side,
             "FROZEN_TRANSITION_COUNTS_AND_PROBABILITIES")
    a_prior, a_persist = model._frozen_transition(expected_activity, int(activity_known.sum()), int(active.sum()))
    s_prior, s_persist = model._frozen_transition(expected_side, int(side.sum()), int(np.count_nonzero(up & side)))

    design, _ = model._design(index)
    coefficients = np.asarray(witness["coefficients"], dtype=np.float64)
    config = model.SCOPED_CONFIG
    norm, tol = witness["gradient_inf_norm_sum"], config["tol"]
    _require(witness["converged"] is witness["optimizer_success"] is witness["gradient_sum_within_gtol"] is True
             and witness["optimizer_status"] == 0 and witness["termination"] == "RAW_GRADIENT_WITHIN_TOLERANCE"
             and 0 <= norm <= tol and coefficients.shape == (80,)
             and coefficients.shape == (design.shape[1],) and np.isfinite(coefficients).all(),
             "FROZEN_80_COEFFICIENTS_AND_TERMINATION")
    fit_codes = fit_code[side]
    grouped = np.bincount(fit_codes, minlength=len(model.TRUTH_TABLE))
    positive = np.bincount(fit_codes[up[side]], minlength=len(model.TRUTH_TABLE))
    selected = grouped > 0
    _require(int(selected.sum()) == witness["cell_count"], "EXACT_FROZEN_GROUPED_SUPPORT")
    baseline = s_persist[model.TRUTH_TABLE[:, index]]
    objective, gradient = model._objective(coefficients, design[selected], baseline[selected], grouped[selected],
                                            positive[selected], config["C"])
    grad_inf = float(np.max(np.abs(gradient)))
    _require(np.isclose(objective, witness["objective_sum"], rtol=1e-13, atol=1e-12)
             and np.isclose(grad_inf, norm, rtol=1e-10, atol=1e-11)
             and grad_inf <= tol, "RECONSTRUCTED_L2_OBJECTIVE_AND_GRADIENT")
    return a_prior, a_persist, s_prior, s_persist, baseline + design @ coefficients


def bound_fold(arrays, fit_result, year):
    """Authenticate the genuine prefix, frozen offsets, and paired validation roles."""
    fit, score, old = _fold_scope(arrays, fit_result, year)
    columns = {tf: {key: arrays[key][:, i] for key in metrics._LABELS} for i, tf in enumerate(TIMEFRAMES)}
    states = np.column_stack([metrics._current_state(labels) for labels in columns.values()])
    code = np.ravel_multi_index(states.T, model.CODE_SHAPE)
    fit_code, score_code = code[fit], code[score]
    heads = {}
    for i, (tf, labels) in enumerate(columns.items()):
        fit_masks = metrics._masks(labels, fit)
        score_masks = metrics._masks(labels, score)
        old_target = old["targets"][tf]
        fit_own, score_own = states[fit, i], states[score, i]
        a_prior, a_persist, s_prior, s_persist, newton = _validated_newton_target(
            i, old_target, fit_masks, fit_own, fit_code)
        a_score = None if a_persist is None else a_persist[score_own]
        a_score_prior = None if a_prior is None else np.full(len(score), a_prior)
        score_newton = newton[score_code]
        refs = {
            "prior": (a_score_prior, np.full(len(score), s_prior)),
            "persistence": (a_score, s_persist[score_own]),
            "newton": (a_score, score_newton),
        }
        heads[tf] = {"fit_y": fit_masks[3], "fit_known": fit_masks[2], "fit_offset": newton[fit_code],
                     "score_y": score_masks[3], "score_known": score_masks[2], "score_offset": score_newton,
                     "score_masks": score_masks, "references": refs, "archive": old_target}
    result = {"fit": fit, "score": score, "heads": heads,
              "fit_end_exclusive_ns": old["fit_end_exclusive_ns"], "score_start_ns": old["score_start_ns"],
              "score_end_exclusive_ns": old["score_end_exclusive_ns"]}
    for key in ("fit_y", "fit_known", "fit_offset", "score_y", "score_known", "score_offset"):
        result[key] = np.column_stack([h[key] for h in heads.values()])
    return result


def _h4_sensitivity(issue, actual, reference, candidate):
    week = (issue - 4 * model.clock.DAY_NS) // (7 * model.clock.DAY_NS)
    tick = model.links.targets.TICK_NS
    run = np.cumsum(np.r_[True, (np.diff(issue) != tick) | (actual[1:] != actual[:-1])])
    signs = np.where(actual, -1, 1)
    differences = {
        "NLL": np.logaddexp(0.0, signs * reference) - np.logaddexp(0.0, signs * candidate),
        "Brier": (expit(reference) - actual) ** 2 - (expit(candidate) - actual) ** 2,
    }
    utc_blocks = issue // H4_NS
    return {k: {"four_hour_UTC_issuance_block": _score_units(utc_blocks, gain),
                "UTC_week": _score_units(week, gain),
                "contiguous_known_side_M5_run": _score_units(run, gain)}
            for k, gain in differences.items()}


def score_feature_fold(arrays, fit_result, year, residual_score):
    """Score only an already convergence-checked finite residual for this full fold."""
    bound = bound_fold(arrays, fit_result, year)
    return _score_feature_bound(arrays, bound, year, residual_score)


def _score_feature_bound(arrays, bound, year, residual_score):
    score = bound["score"]
    _require(isinstance(residual_score, np.ndarray) and residual_score.shape == (len(score), len(TIMEFRAMES))
             and residual_score.dtype == np.float64 and np.isfinite(residual_score).all(),
             "FINITE_COMPLETE_FEATURE_LOGIT_CORRECTIONS")
    issue = arrays["issue_ns"][score]
    targets = {}
    for i, (tf, head) in enumerate(bound["heads"].items()):
        mask = head["score_masks"]
        archived = head["archive"]
        newton_activity, newton_side = head["references"]["newton"]
        candidate = newton_side + residual_score[:, i]
        _require(np.isfinite(candidate).all(), "FINITE_COMBINED_FEATURE_LOGITS:" + tf)
        logits = {**head["references"], "candidate": (newton_activity, candidate)}
        arms = {name: model._summarize(activity, side, mask) for name, (activity, side) in logits.items()}
        support = metrics._support(mask, slice(None))
        _require(support == archived["score_support"]
                 and arms["prior"] == archived["arms"]["prior"]
                 and arms["persistence"] == archived["arms"]["persistence"]
                 and arms["newton"] == archived["arms"]["candidate"], "EXACT_ARCHIVED_SCORE_CONSERVATION:" + tf)
        selected = mask[2]
        _require(arms["candidate"]["activity"] == arms["newton"]["activity"] == arms["persistence"]["activity"],
                 "UNCHANGED_ACTIVITIES:" + tf)
        possible_joint = newton_activity is not None
        if possible_joint:
            _require(arms["candidate"]["joint"]["one_vs_rest"]["QUIET"] == arms["newton"]["joint"]["one_vs_rest"]["QUIET"],
                     "UNCHANGED_QUIET_MARGINAL:" + tf)
        gains = {
            name: {"side": model._gains(arms["candidate"]["side"], arms[name]["side"], model.SIDE_METRICS),
                   "joint": model._gains(arms["candidate"]["joint"], arms[name]["joint"], model.JOINT_METRICS)
                            if possible_joint else None}
            for name in REFERENCES
        }
        side_pass = all(value is not None and value > 0.0 for v in gains.values() for value in v["side"].values())
        joint_pass = (all(value is not None and value > 0.0 for v in gains.values() for value in v["joint"].values())
                      if possible_joint else None)
        result = {"support": support, "arms": arms, "gains": gains, "strict_side_gain_over_all_three": side_pass,
                  "strict_joint_gain_over_all_three": joint_pass,
                  "joint_scope": ("fixed activity plus feature-conditional side" if possible_joint else
                                  "side-only because there were zero known QUIET outcomes in the prefix"),
                  "activity_and_quiet_marginal_unchanged_from_state_controls": True}
        if tf == "H4":
            result["dependence_sensitivity_vs_newton"] = _h4_sensitivity(
                issue[selected], mask[3][selected], newton_side[selected], candidate[selected])
        targets[tf] = result
    return {"year": str(year), "fit_rows": len(bound["fit"]), "score_rows": len(score),
            "fit_end_exclusive_ns": bound["fit_end_exclusive_ns"], "score_start_ns": bound["score_start_ns"],
            "score_end_exclusive_ns": bound["score_end_exclusive_ns"],
            "targets": targets, "test_data_used": False}


def qualify_feature_scores(folds, converged):
    """Require convergence and strict per-head improvements in every declared year."""
    return _qualify_scores(folds, converged, REFERENCES, "strict_side_gain_over_all_three")


def _qualify_scores(folds, converged, references, strict_side_key):
    years = {str(year) for year in model.clock.YEARS}
    _require(set(folds) == set(converged) == years
             and all(set(fold) == set(TIMEFRAMES) and all(type(ok) is bool for ok in fold.values())
                     for fold in converged.values()),
             "EXACT_PER_HEAD_CONVERGENCE")
    results = {}
    for tf in TIMEFRAMES:
        items = {year: folds[year]["targets"][tf] for year in sorted(years)}
        support = sum(item["arms"]["candidate"]["side"]["known"] for item in items.values())
        _require(support > 0, "CUMULATIVE_KNOWN_ACTIVE_SUPPORT:" + tf)
        cumulative = {
            name: {metric: sum(item["arms"][name]["side"][metric + "_sum"]
                               - item["arms"]["candidate"]["side"][metric + "_sum"] for item in items.values()) / support
                   for metric in ("NLL", "Brier")}
            for name in references
        }
        passed_years = {year: converged[year][tf] and item[strict_side_key]
                        for year, item in items.items()}
        passed = all(passed_years.values()) and all(gain > 0 for arm in cumulative.values() for gain in arm.values())
        results[tf] = {"qualified": passed, "qualified_by_year": passed_years,
                       "cumulative_known_active_side_rows": support,
                       "cumulative_side_proper_score_gains_all_references": cumulative}
    return {"passed_all_five_timeframes": all(r["qualified"] for r in results.values()), "by_timeframe": results}


def _require_converged_warm_fold(warm_fold, bound):
    fit = warm_fold["fit"]
    _require(fit["converged"] is True and fit["certificate_status"] == "COMPLETE"
             and fit["fit_rows"] == warm_fold["fit_normalization"]["fit_rows"] == len(bound["fit"])
             and set(fit["heads"]) == set(TIMEFRAMES), "EXACT_WARM_FEATURE_FIT_PREFIX")
    for tf, head in bound["heads"].items():
        known, y = head["fit_known"], head["fit_y"]
        saved = fit["heads"][tf]
        _require(saved["converged"] is saved["gradient_certificate_passed"] is True
                 and saved["known"] == int(known.sum())
                 and saved["UP"] == int(np.count_nonzero(known & y))
                 and saved["DOWN"] == int(np.count_nonzero(known & ~y)),
                 "EXACT_WARM_FEATURE_FIT_SUPPORT:" + tf)


def score_interaction_fold(arrays, frozen_state, warm_fold, year, frozen_feature_residual, interaction_residual):
    """Score one extra residual against all four matched references in this year."""
    bound = bound_fold(arrays, frozen_state, year)
    _require_converged_warm_fold(warm_fold, bound)
    frozen = _score_feature_bound(arrays, bound, year, frozen_feature_residual)
    _require(frozen == warm_fold["scores"], "EXACT_ARCHIVED_WARM_FEATURE_SCORE_REPLAY")
    _require(isinstance(interaction_residual, np.ndarray)
             and interaction_residual.shape == frozen_feature_residual.shape
             and interaction_residual.dtype == np.float64 and np.isfinite(interaction_residual).all(),
             "FINITE_COMPLETE_INTERACTION_LOGITS")
    combined = frozen_feature_residual + interaction_residual
    result = _score_feature_bound(arrays, bound, year, combined)
    result["exact_archived_warm_feature_score_replayed"] = True

    for tf, candidate in result["targets"].items():
        warm = frozen["targets"][tf]
        arms = candidate["arms"]
        _require(candidate["support"] == warm["support"]
                 and all(arms[name] == warm["arms"][name] for name in REFERENCES),
                 "INTERACTION_EXACT_FROZEN_FASITS_AND_STATE_REFERENCES:" + tf)
        arms["warm_features"] = warm["arms"]["candidate"]
        current, reference = arms["candidate"], arms["warm_features"]
        _require(current["activity"] == reference["activity"], "INTERACTION_ACTIVITY_FIXED:" + tf)
        joint = current["joint"]
        if joint is not None:
            _require(joint["one_vs_rest"]["QUIET"] == reference["joint"]["one_vs_rest"]["QUIET"],
                     "INTERACTION_QUIET_FIXED:" + tf)
        candidate["gains"]["warm_features"] = {
            "side": model._gains(current["side"], reference["side"], model.SIDE_METRICS),
            "joint": model._gains(joint, reference["joint"], model.JOINT_METRICS) if joint is not None else None,
        }
        candidate["strict_side_gain_over_all_four"] = all(
            gain is not None and gain > 0.0 for name in INTERACTION_REFERENCES
            for gain in candidate["gains"][name]["side"].values())
        candidate["strict_joint_gain_over_all_four"] = (all(
            gain is not None and gain > 0.0 for name in INTERACTION_REFERENCES
            for gain in candidate["gains"][name]["joint"].values()) if joint is not None else None)
    h4 = TIMEFRAMES.index("H4")
    known, actual = bound["score_known"][:, h4], bound["score_y"][:, h4]
    frozen_warm_logit = bound["score_offset"][:, h4] + frozen_feature_residual[:, h4]
    interaction_logit = bound["score_offset"][:, h4] + combined[:, h4]
    result["targets"]["H4"]["dependence_sensitivity_vs_warm_features"] = _h4_sensitivity(
        arrays["issue_ns"][bound["score"]][known], actual[known],
        frozen_warm_logit[known], interaction_logit[known])
    return result


def qualify_interaction_scores(folds, convergence):
    """Require all five side metrics against all four arms on every converged annual fold."""
    return _qualify_scores(folds, convergence, INTERACTION_REFERENCES, "strict_side_gain_over_all_four")


def _feature_later_span(activity, side, masks, span, archived):
    local_masks = tuple(value[span] for value in masks)
    support = metrics._support(local_masks, slice(None))
    _require(support == archived["support"], "LATER_MATCHED_SUPPORT")
    candidate = model._summarize(None if activity is None else activity[span], side[span], local_masks)
    former = archived["arms"]
    arms = {"candidate": candidate, "newton": former["candidate"],
            "persistence": former["persistence"], "prior": former["prior"]}
    _require(candidate["activity"] == arms["newton"]["activity"] == arms["persistence"]["activity"],
             "LATER_UNCHANGED_ACTIVITY")
    joint = candidate["joint"]
    if joint is None:
        _require(all(arm["joint"] is None for arm in arms.values()), "LATER_FROZEN_SIDE_ONLY_ROLE")
    else:
        _require(joint["one_vs_rest"]["QUIET"] == arms["newton"]["joint"]["one_vs_rest"]["QUIET"],
                 "LATER_UNCHANGED_QUIET_MARGINAL")
    gains = {
        name: {"side": model._gains(candidate["side"], arms[name]["side"], model.SIDE_METRICS),
               "joint": model._gains(joint, arms[name]["joint"], model.JOINT_METRICS)
                        if joint is not None else None}
        for name in REFERENCES
    }
    return {"support": support, "arms": arms, "gains": gains}


def _equal_month_side_means(monthly):
    means = {}
    for arm in ("candidate", *REFERENCES):
        means[arm] = {}
        for metric in model.SIDE_METRICS:
            values = [monthly[month]["arms"][arm]["side"][metric] for month in model.LATER_MONTHS]
            means[arm][metric] = sum(values) / len(values) if all(v is not None for v in values) else None
    gains = {arm: model._gains(means["candidate"], means[arm], model.SIDE_METRICS) for arm in REFERENCES}
    return {"arms": means, "gains": gains}


def _later_decision(pooled, monthly):
    pooled_pass = {name: all(gain is not None and gain > 0.0 for gain in pooled["gains"][name]["side"].values())
                   for name in REFERENCES}
    monthly_wins = {}
    for arm in REFERENCES:
        monthly_wins[arm] = [
            month for month in model.LATER_MONTHS
            if all((gain := monthly[month]["gains"][arm]["side"][metric]) is not None and gain > 0.0
                   for metric in ("NLL", "Brier"))
        ]
    monthly_pass = {name: len(wins) >= 3 for name, wins in monthly_wins.items()}
    return {"pooled_all_five_side_metrics_strict": pooled_pass,
            "months_won_both_side_proper_scores": monthly_wins,
            "monthly_majority_both_proper_scores_strict": monthly_pass,
            "passed_later_side_gate": all(pooled_pass.values()) and all(monthly_pass.values())}


def score_frozen_feature_later(a, frozen_state, original_later, residual):
    """Add immutable feature corrections to the verified Jan–May state forecasts."""
    issue = a["issue_ns"]
    _require(isinstance(residual, np.ndarray) and residual.shape == (len(issue), len(TIMEFRAMES))
             and residual.dtype == np.float64 and np.isfinite(residual).all(), "LATER_FULL_FINITE_RESIDUAL_AXIS")
    _require(model.score_frozen_later(a, frozen_state) == original_later,
             "EXACT_ARCHIVED_LATER_STATE_REPLAY")
    tables = model.frozen_later_tables(frozen_state)
    rows = np.flatnonzero(a["score_mature"])
    issue_at_score = issue[rows]
    month_at_score = issue_at_score.astype("datetime64[ns]").astype("datetime64[M]")
    month_spans = {month: month_at_score == np.datetime64(month, "M") for month in model.LATER_MONTHS}
    state = np.column_stack([metrics._current_state({
        key: a[key][rows, i] for key in metrics._LABELS if key.startswith("current_")
    }) for i in range(len(TIMEFRAMES))])
    codes = np.ravel_multi_index(state.T, model.CODE_SHAPE)

    targets = {}
    for i, tf in enumerate(TIMEFRAMES):
        table = tables[tf]
        archived = original_later["targets"][tf]
        masks = metrics._masks({key: a[key][:, i] for key in metrics._LABELS}, rows)
        persistence = table["activity_persistence"]
        activity = None if persistence is None else persistence[state[:, i]]
        newton = table["side_by_code"][codes]
        side = newton + residual[rows, i]
        _require(np.isfinite(side).all(), "LATER_FINITE_CORRECTED_LOGITS:" + tf)
        pooled = _feature_later_span(activity, side, masks, slice(None), archived["pooled"])
        monthly = {month: _feature_later_span(activity, side, masks, span, archived["monthly"][month])
                   for month, span in month_spans.items()}
        target = {"pooled": pooled, "monthly": monthly, "equal_month_side_means": _equal_month_side_means(monthly),
                  "joint_scope": archived["joint_scope"], "decision": _later_decision(pooled, monthly),
                  "frozen_state_gradient_inf_norm_sum": archived["frozen_gradient_inf_norm_sum"]}
        if tf == "H4":
            known, up = masks[2:]
            reference_logits = {"newton": newton, "persistence": table["side_persistence"][state[:, i]],
                                "prior": np.full(len(rows), table["side_prior"])}
            target["dependence_sensitivity"] = (
                {name: _h4_sensitivity(issue_at_score[known], up[known], logits[known], side[known])
                 for name, logits in reference_logits.items()} if known.any() else None)
        targets[tf] = target
    passed = {tf: evaluated["decision"]["passed_later_side_gate"] for tf, evaluated in targets.items()}
    limits = {key: original_later[key] for key in (
        "frozen_fit_fold", "frozen_fit_end_exclusive_ns", "date_start_ns", "date_end_exclusive_ns",
        "common_monthly_maturity_purge_minutes", "target_leads_minutes", "target_timeframes",
        "input_rows", "score_rows", "purged_rows",
    )}
    return {"schema_version": "gx1_five_tf_frozen_feature_later_score_v1", **limits, "targets": targets,
            "passed_later_side_gate_by_timeframe": passed, "all_five_passed_later_side_gate": all(passed.values()),
            "exact_archived_state_reference_replayed": True, "historical_project_DEV_previously_used": True,
            "fit_calls": 0, "test_data_used": False}
