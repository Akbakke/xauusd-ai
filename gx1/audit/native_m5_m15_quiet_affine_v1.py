"""Calibrate the frozen M15 QUIET +15 probability on its mature 2025 OOF axis."""

import math

import numpy as np

from gx1.audit import native_m5_h4_probability_calibration_v1 as affine
from gx1.audit import native_m5_m15_quiet_native_lead_score_v1 as native
from gx1.utils.artifact_primitives_v1 import canonical_json_sha256


quiet = native.quiet
SCHEMA = "gx1_native_m5_m15_quiet_affine_v1"
ARM = "structural_raw"
STATE = "own_state"
AFFINE_STATE = "affine_own_state"
LEGACY_ARMS = ("slope_native", "slope_own_state")
METRICS = (*native.SUMS, *native.MEANS)


def _need(ok, detail):
    if not ok:
        raise ValueError("M15_QUIET_AFFINE_" + detail)


def _inputs(labels, reference, residual):
    zeros = np.zeros(len(quiet.HORIZONS), dtype=np.float64)
    issue, (_, table), _ = quiet._inputs(labels, reference, residual, {arm: zeros for arm in quiet.OFFSET_ARMS})
    known = labels["state_activity_known"][:, quiet.TF_INDEX]
    active = labels["state_activity"][:, quiet.TF_INDEX]
    _need(not np.any(active & ~known)
          and not np.any(known & (labels["endpoint_source_rows"] <= labels["source_rows"][:, None])),
          "EXACT_ACTIVITY_AND_ENDPOINT_SUPPORT")
    state = quiet.score.prior.own_state(labels, quiet.TF_INDEX)
    own = table[quiet.TF_INDEX, state, quiet.NATIVE]
    logits = {ARM: own + residual, STATE: own}
    _need(np.isfinite(logits[ARM]).all(), "FINITE_STRUCTURAL_LOGITS")
    confirmed = labels["current_direction_known"][:, quiet.TF_INDEX]
    up = labels["current_up"][:, quiet.TF_INDEX]
    selections = {"native_query": slice(None), "native_UP": confirmed & up,
                  "native_DOWN": confirmed & ~up, "native_UNKNOWN": ~confirmed}
    return issue, known, active, logits, selections


def _report(logits, known, positive):
    report = quiet.score._rank_report(logits, known, positive)
    count = report["support"]["known_count"]
    for arm, values in logits.items():
        total = float(quiet._probability(values[known]).sum()) if count else None
        report["arms"][arm].update(probability_sum=total, mean_probability=total / count if count else None)
    return report


def _match_arm(actual, expected, detail):
    _need(native._matching_fields(actual, expected, METRICS)
          and all(actual[field] == expected[field] for field in native.RANK_FIELDS), detail)
    return len(METRICS) + len(native.RANK_FIELDS)


def _replay(report, archived, scope):
    _need(report["support"] == archived["support"], "ARCHIVED_NATIVE_SUPPORT:" + scope)
    return 1 + _match_arm(report["arms"][ARM], archived["full_lead"], "ARCHIVED_STRUCTURAL:" + scope) + _match_arm(
        report["arms"][STATE], archived["references"][STATE], "ARCHIVED_OWN_STATE:" + scope,
    )


def _strict_rank(before, after, raw_report, adjusted_report, detail):
    result = quiet._rank_parity(before, after, raw_report, adjusted_report, kind="M15_QUIET_AFFINE")
    _need(result["merged_adjacent_score_boundaries"] == 0 and result["exact_rank_metrics"],
          "EXACT_RANK_AND_TIES:" + detail)
    return result


def fit(labels, reference, residual, archived_scope):
    """Fit one global map per arm on the previously scored known +15 activity rows."""
    issue, known_grid, active, logits, selections = _inputs(labels, reference, residual)
    start, end = affine.links._axis(int(affine.FOLD))
    _need(start <= issue[0] <= issue[-1] < end - affine.links.PURGE_NS, "EXACT_MATURE_2025_OOF_AXIS")
    known, positive = known_grid[:, quiet.NATIVE], ~active[:, quiet.NATIVE]
    checks = 0
    for scope, selected in selections.items():
        report = _report({arm: values[selected] for arm, values in logits.items()},
                         known[selected], positive[selected])
        checks += _replay(report, archived_scope["scores"][scope], scope)

    y = positive[known]
    _need(y.any() and (~y).any(), "BOTH_ACTIVITY_CLASSES_REQUIRED")
    prevalence = float(y.mean())
    arms = {}
    for arm, values in logits.items():
        z = values[known]
        solved = affine._fit(issue[known], y, z)
        parameters = solved[affine.AFFINE]
        _need(solved["converged"] is True and parameters["slope_on_raw_logit"] > 0.0
              and parameters["ranking_flat_at_boundary"] is False, "CERTIFIED_POSITIVE_AFFINE:" + arm)
        coefficients = {key: solved[key] for key in (affine.LEVEL, affine.AFFINE)}
        adjusted = affine._adjust(z, coefficients)
        report = _report({arm: z, **adjusted}, np.ones(len(y), dtype=np.bool_), y)["arms"]
        parity = {name: _strict_rank(z, values, report[arm], report[name], arm + ":" + name)
                  for name, values in adjusted.items()}
        probability = {name: report[name]["mean_probability"] for name in (arm, *adjusted)}
        _need(all(abs(probability[name] - prevalence) <= affine.GRAD_TOL for name in adjusted),
              "FIT_PROBABILITY_IDENTITY:" + arm)
        arms[arm] = {**coefficients, "converged": True, "known_raw_logit_sha256": solved["raw_logit_sha256"],
                     "mean_probability": probability, "fit_NLL": solved["fit_NLL"], "rank_parity": parity}

    digest = quiet.score.prior.state_owner.digest
    doc = {
        "schema_version": SCHEMA, "timeframe": quiet.TF, "lead_minutes": quiet.NATIVE_LEAD,
        "reference_sha256": canonical_json_sha256(reference), "fit_rows": len(issue),
        "first_issue_ns": int(issue[0]), "last_issue_ns": int(issue[-1]),
        "fit_end_exclusive_ns": int(end),
        "last_common_target_maturity_ns": int(issue[-1]) + int(affine.links.PURGE_NS),
        "issue_ns_sha256": digest(issue), "source_rows_sha256": digest(labels["source_rows"]),
        "known_issue_ns_sha256": digest(issue[known]), "known_source_rows_sha256": digest(labels["source_rows"][known]),
        "known_truth_sha256": digest(y), "known_rows": len(y), "quiet_rows": int(y.sum()),
        "quiet_rate": prevalence, "archive_checks": checks, "arms": arms,
    }
    return {**doc, "fit_sha256": canonical_json_sha256(doc)}


def _frozen(fits, reference):
    _need(fits["schema_version"] == SCHEMA and fits["timeframe"] == quiet.TF
          and fits["lead_minutes"] == quiet.NATIVE_LEAD and set(fits["arms"]) == {ARM, STATE}
          and fits["reference_sha256"] == canonical_json_sha256(reference)
          and fits["fit_sha256"] == canonical_json_sha256({key: val for key, val in fits.items() if key != "fit_sha256"}),
          "EXACT_FROZEN_AFFINE")
    for arm, item in fits["arms"].items():
        p = item[affine.AFFINE]
        _need(item["converged"] is True and p["ranking_flat_at_boundary"] is False
              and 0.0 < p["slope_on_standardized_logit"] and 0.0 < p["scale"]
              and p["slope_on_raw_logit"] == p["slope_on_standardized_logit"] / p["scale"]
              and all(abs(item["mean_probability"][name] - fits["quiet_rate"]) <= affine.GRAD_TOL
                      for name in (affine.LEVEL, affine.AFFINE)), "EXACT_POSITIVE_MAP:" + arm)
    return fits["arms"]


def _legacy(legacy, raw, scope):
    _need(legacy["support"] == raw["support"], "LEGACY_NATIVE_SUPPORT:" + scope)
    checks = 1
    for arm in quiet.FIXED:
        checks += _match_arm(legacy["arms"][arm], raw["references"][arm], "LEGACY_RAW_ARM:" + scope + ":" + arm)
    for key, source in zip(LEGACY_ARMS, ("native", "own_state")):
        _need(all(legacy["arms"][key][field] == legacy["arms"][source][field] for field in quiet.RANK),
              "LEGACY_AFFINE_RANK:" + scope + ":" + key)
        checks += len(quiet.RANK)
    return {"legacy_" + arm: legacy["arms"][arm] for arm in LEGACY_ARMS}, checks


def _sum_report(count, positive, rows, sums):
    return quiet._proper_report(count, positive, rows, (sums,), ("value",))["arms"]["value"]


def _pool(known, active, archived, native_scores, intercept):
    rows = known.size
    count = int(known.sum())
    positive = int(np.count_nonzero(known & ~active))
    support = quiet.score._support(rows, count, positive)
    raw = archived["scores"]["pooled"]
    retained = archived["frozen_287"]
    at_native = native_scores["support"]
    other_count = count - at_native["known_count"]
    other_positive = positive - at_native["positive_count"]
    _need(support == raw["support"] and retained["support"] == quiet.score._support(
        rows - len(known), other_count, other_positive,
    ) and retained["split_minus_all_288"] == {key: 0.0 if other_count else None for key in native.SUMS},
          "EXACT_ARCHIVED_287_SUPPORT")

    def splice(other, native_score):
        sums = [math.fsum((part, native_score[key] or 0.0)) for part, key in zip(other, native.SUMS)]
        return _sum_report(count, positive, rows, sums)

    fixed = [retained["all_288"][key] or 0.0 for key in native.SUMS]
    raw_native = native_scores["references"][ARM]
    _need(native._matching_fields(splice(fixed, raw_native), raw["full_lead"], METRICS),
          "EXACT_STRUCTURAL_288_REPLAY")
    own = native_scores["references"][STATE]
    own_fixed = [math.fsum((raw["references"][STATE][key] or 0.0, -(own[key] or 0.0))) for key in native.SUMS]
    structural = splice(fixed, native_scores["full_lead"])
    matched_own = splice(own_fixed, native_scores["references"][AFFINE_STATE])
    pool = {"support": support, "full_lead": structural,
            "references": {**raw["references"], ARM: raw["full_lead"], AFFINE_STATE: matched_own}}
    level = {ARM: splice(fixed, intercept[ARM]), STATE: splice(own_fixed, intercept[STATE])}
    gain = {key: raw["references"]["all_288"][key] - structural[key] if count else None for key in quiet.PROPER}
    return pool, level, retained, gain


def compare(labels, reference, residual, fits, archived_scope, legacy_scope):
    """Score the frozen maps with exactly the same +15 support and archived 287 projection."""
    issue, known_grid, active, logits, selections = _inputs(labels, reference, residual)
    arms = _frozen(fits, reference)
    _need((legacy_scope["rows"], legacy_scope["first_issue_ns"], legacy_scope["last_issue_ns"])
          == (len(issue), int(issue[0]), int(issue[-1])), "EXACT_LEGACY_SCORE_AXIS")
    known, positive = known_grid[:, quiet.NATIVE], ~active[:, quiet.NATIVE]
    maps = {arm: affine._adjust(z, arms[arm]) for arm, z in logits.items()}
    legacy = legacy_scope["QUIET"]["native_query"]
    carry = {**logits, "affine_native": maps[ARM][affine.AFFINE], AFFINE_STATE: maps[STATE][affine.AFFINE],
             "intercept_native": maps[ARM][affine.LEVEL], "intercept_own_state": maps[STATE][affine.LEVEL]}
    _need(all(np.isfinite(values).all() for values in carry.values()), "FINITE_APPLIED_MAPS")
    scores, level, parity, checks = {}, {}, {}, 1
    for scope, selected in selections.items():
        values = {arm: z[selected] for arm, z in carry.items()}
        keep = known[selected]
        report = _report(values, keep, positive[selected])
        old = archived_scope["scores"][scope]
        checks += _replay(report, old, scope)
        legacy_cell = legacy if scope == "native_query" else legacy["by_issue_mode"][scope.removeprefix("native_")]
        refs, compared = _legacy(legacy_cell, old, scope)
        checks += compared
        reports = report["arms"]
        parity[scope] = {
            name: _strict_rank(values[arm][keep], values[name][keep], reports[arm], reports[name], scope + ":" + name)
            for arm, name in ((ARM, "affine_native"), (STATE, AFFINE_STATE),
                              (ARM, "intercept_native"), (STATE, "intercept_own_state"))
        }
        scores[scope] = {"support": report["support"], "full_lead": reports["affine_native"],
                         "references": {**old["references"], ARM: reports[ARM],
                                        AFFINE_STATE: reports[AFFINE_STATE], **refs}}
        level[scope] = {ARM: reports["intercept_native"], STATE: reports["intercept_own_state"]}

    scores["pooled"], level["pooled"], frozen_287, gain = _pool(
        known_grid, active, archived_scope, scores["native_query"], level["native_query"],
    )
    return {"scores": scores, "archive_checks": checks + 2 + len(METRICS), "frozen_287": frozen_287,
            "pooled_gain_vs_all_288": gain, "intercept_only": level, "rank_parity": parity}
