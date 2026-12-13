"""Authenticate paired feature residual offsets and score the frozen references."""

import numpy as np
from scipy.special import expit

from gx1.audit import native_m5_five_tf_probability_model_v1 as model
from gx1.audit import native_m5_h1_dynamic_linear_v1 as metrics
from gx1.audit.native_m5_h4_transfer_review_v1 import H4_NS, _score_units


TIMEFRAMES = model.TIMEFRAMES
REFERENCES = ("prior", "persistence", "newton")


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
    """Require all sixteen role facts and every chronological per-head gain."""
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
            for name in REFERENCES
        }
        passed_years = {year: converged[year][tf] and item["strict_side_gain_over_all_three"]
                        for year, item in items.items()}
        passed = all(passed_years.values()) and all(gain > 0 for arm in cumulative.values() for gain in arm.values())
        results[tf] = {"qualified": passed, "qualified_by_year": passed_years,
                       "cumulative_known_active_side_rows": support,
                       "cumulative_side_proper_score_gains_all_references": cumulative}
    return {"passed_all_five_timeframes": all(r["qualified"] for r in results.values()), "by_timeframe": results}
