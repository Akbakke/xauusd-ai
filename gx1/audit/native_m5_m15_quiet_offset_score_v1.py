"""Frozen M15 QUIET replay and development gate for matched lead offsets."""

import numpy as np

from gx1.audit import native_m5_turn_quiet_readout_score_v1 as score


SOURCE = "gx1/audit/native_m5_m15_quiet_offset_score_v1.py"
TF = "M15"
TF_INDEX = score.TIMEFRAMES.index(TF)
HORIZONS = score.HORIZONS
NATIVE_LEAD = score.NATIVE_LEADS[TF]
NATIVE = HORIZONS.index(NATIVE_LEAD)
MONTHS = tuple(f"2026-{i:02d}" for i in range(1, 6))
SCORE_KEYS = (
    "issue_ns", "source_rows", "endpoint_source_rows", "state_activity", "state_activity_known",
    *score.prior.CURRENT_KEYS,
)
FIXED = ("prefix_prior", "own_state", "native")
OFFSET_ARMS = {"own_state": "offset_own_state", "native": "offset_native"}
ARMS = (*FIXED, *OFFSET_ARMS.values())
SLOPE_ARMS = {"offset_own_state": "slope_own_state", "offset_native": "slope_native"}
ALL_SLOPE_ARMS = (*ARMS, *SLOPE_ARMS.values())
BLEND_ARMS = ("global_blend", "band_blend")
ALL_BLEND_ARMS = (*ALL_SLOPE_ARMS, *BLEND_ARMS)
ALL_LEAD_BLEND_ARMS = (*ALL_BLEND_ARMS, "lead_blend")
BAND_ENDS = tuple(score.NATIVE_LEADS[tf] for tf in score.TIMEFRAMES)
RANK_REFERENCES = ("prefix_prior", "own_state", "offset_own_state")
PROPER_REFERENCES = (*FIXED, "offset_own_state")
PROPER = ("NLL", "Brier")
RANK = ("AUC", "positive_AP", "negative_AP")
SCOPES = ("pooled", "native_query")
MINIMUM_MONTHS = 3


def _need(ok, label):
    if not ok:
        raise ValueError("M15_QUIET_OFFSET_SCORE_" + label)


def _inputs(labels, reference, eta, offsets):
    issue = labels["issue_ns"]
    _need(isinstance(issue, np.ndarray) and issue.dtype == np.int64 and issue.ndim == 1
          and len(issue) > 0 and issue[0] > 0 and np.all(issue[1:] > issue[:-1])
          and np.all(issue % score.prior.TICK_NS == 0)
          and issue[-1] <= np.iinfo(np.int64).max - score.LEADS_NS[-1], "EXACT_ISSUE_AXIS")
    axis = reference["fit_axis"]
    _need(axis["last_target_maturity_ns"] < axis["fit_cutoff_ns"] <= issue[0], "EXACT_FROZEN_PREFIX")
    for key in SCORE_KEYS:
        score.existing._array(labels, key, score.targets._direction_path_shape(key, len(issue)),
                              score.targets.DIRECTION_PATH_ARRAY_DTYPES[key])
    source = labels["source_rows"]
    _need(source[0] >= 0 and np.all(source[1:] > source[:-1]), "EXACT_SOURCE_AXIS")
    _need(isinstance(eta, np.ndarray) and eta.dtype == np.float64 and eta.shape == issue.shape
          and np.isfinite(eta).all(), "FINITE_FROZEN_QUIET_RESIDUAL")
    _need(set(offsets) == set(OFFSET_ARMS), "MATCHED_OFFSET_ARMS")
    shifts = {}
    for arm in OFFSET_ARMS:
        z = np.asarray(offsets[arm])
        _need(z.dtype == np.float64 and z.shape == (len(HORIZONS),) and np.isfinite(z).all(),
              "EXACT_F64_OFFSETS:" + arm)
        shifts[arm] = z
    _need(tuple(reference["timeframes"]) == score.TIMEFRAMES
          and tuple(reference["horizons_minutes"]) == HORIZONS
          and tuple(reference["state_axis"]) == score.prior.STATE_AXIS, "EXACT_FROZEN_REFERENCE_AXES")
    head = reference["quiet"]
    shape = (len(score.TIMEFRAMES), len(HORIZONS))
    global_z = score.existing._logits(head["global"], "logit", shape).astype(np.float64)
    state_z = score.existing._logits(head["by_state"], "logit",
                                     (shape[0], len(score.prior.STATE_AXIS), shape[1])).astype(np.float64)
    return issue, (global_z, state_z), shifts


def _slope_geometry(slope_fit, shifts):
    support = slope_fit["support"]
    yes, no = (np.asarray(support[field]) for field in ("positive", "negative"))
    _need(all(a.shape == (len(HORIZONS),) and a.dtype == np.int64 and (a >= 0).all() for a in (yes, no)),
          "EXACT_SLOPE_ANCHOR_SUPPORT")
    anchors = np.asarray(slope_fit["anchors"])
    expected = np.log(yes.astype(np.float64) + 1.0) - np.log(no.astype(np.float64) + 1.0)
    _need(anchors.dtype == np.float64 and np.array_equal(anchors, expected), "EXACT_SLOPE_ANCHORS")
    _need(set(slope_fit["slopes"]) == set(slope_fit["offsets"]) == set(OFFSET_ARMS), "MATCHED_SLOPE_ARMS")
    for arm, offset in shifts.items():
        saved = np.asarray(slope_fit["offsets"][arm])
        slope = slope_fit["slopes"][arm]
        _need(saved.shape == offset.shape and saved.dtype == offset.dtype and saved.tobytes() == offset.tobytes(),
              "EXACT_FROZEN_OFFSET:" + arm)
        _need(type(slope) is float and np.isfinite(slope) and slope > 0, "POSITIVE_SLOPE:" + arm)
    return anchors, slope_fit["slopes"]


def _blend_geometry(blend_fit, slope_fit):
    _need(slope_fit is not None and all(blend_fit[key] == slope_fit[key]
          for key in ("anchors", "offsets", "slopes", "support")), "EXACT_BLEND_SLOPE_PARENT")
    ends = tuple(blend_fit["band_ends"])
    _need(ends == BAND_ENDS, "EXACT_NATIVE_BLEND_BANDS")
    global_weight = blend_fit["global_weight"]
    weights = np.asarray(blend_fit["band_weights"])
    _need(type(global_weight) is float and 0 <= global_weight <= 1
          and weights.dtype == np.float64 and weights.shape == (len(BAND_ENDS),)
          and np.all((weights >= 0) & (weights <= 1)), "EXACT_CONVEX_BLEND_WEIGHTS")
    return global_weight, weights[np.searchsorted(ends, HORIZONS, side="left")]


def _lead_weights(lead_fit, blend_fit):
    fields = ("timeframe", "horizons_minutes", "rows", "first_issue_ns", "last_issue_ns",
              "fit_lower_ns", "fit_upper_exclusive_ns", "issue_ns_sha256", "source_rows_sha256",
              "anchors", "offsets", "slopes", "support", "global_weight", "band_weights", "band_ends")
    _need(blend_fit is not None and lead_fit["band_fit_schema_version"] == blend_fit["schema_version"]
          and all(lead_fit[key] == blend_fit[key] for key in fields), "EXACT_LEAD_BLEND_PARENT_AND_AXIS")
    _need(lead_fit["timeframe"] == TF and tuple(lead_fit["horizons_minutes"]) == HORIZONS,
          "EXACT_LEAD_BLEND_TIMEFRAME_AND_HORIZONS")
    weights = np.asarray(lead_fit["lead_weights"])
    _need(weights.dtype == np.float64 and weights.shape == (len(HORIZONS),)
          and np.all((weights >= 0) & (weights <= 1)), "EXACT_CONVEX_LEAD_BLEND_WEIGHTS")
    return weights


def _blend_logits(state, native, delta, weight):
    if np.isscalar(weight):
        if weight == 0:
            return state
        if weight == 1:
            return native
        return state + weight * delta
    logits = state + weight * delta
    np.copyto(logits, state, where=weight == 0)
    np.copyto(logits, native, where=weight == 1)
    return logits


def _probability(z):
    return np.exp(-np.logaddexp(0.0, -z))


def _proper_report(n, y, rows, sums, arms):
    report = {}
    for arm, (nll, brier, probability) in zip(arms, sums):
        report[arm] = {**score._proper(n, nll, brier),
                     "probability_sum": float(probability) if n else None,
                     "mean_probability": float(probability / n) if n else None}
    return {"support": score._support(rows, n, y), "arms": report}


def _rank_parity(frozen, adjusted, original_scores, adjusted_scores, *, kind="OFFSET"):
    order = np.argsort(frozen, kind="stable")
    left, right = frozen[order], adjusted[order]
    originally_distinct = left[1:] != left[:-1]
    adjusted_distinct = right[1:] != right[:-1]
    _need(np.all(right[1:] >= right[:-1]) and not np.any(~originally_distinct & adjusted_distinct),
          kind + "_CHANGED_STRICT_RANK")
    merged = int(np.count_nonzero(originally_distinct & ~adjusted_distinct))
    same = all(original_scores[k] == adjusted_scores[k] for k in RANK)
    _need(same or merged > 0, kind + "_CHANGED_RANK_METRICS_WITHOUT_NUMERIC_TIES")
    return {"strict_order_preserved": True, "merged_adjacent_score_boundaries": merged,
            "exact_rank_metrics": same}


def _rank_report(logits, known, positive):
    report = score._rank_report(logits, known, positive)
    curves = {arm: z[known] for arm, z in logits.items()}
    n = report["support"]["known_count"]
    for arm, z in curves.items():
        total = float(_probability(z).sum()) if n else None
        report["arms"][arm].update(probability_sum=total, mean_probability=total / n if n else None)
    report["offset_rank_parity"] = {
        arm: _rank_parity(curves[arm], curves[shifted], report["arms"][arm], report["arms"][shifted])
        for arm, shifted in OFFSET_ARMS.items()
    }
    if "slope_native" in curves:
        report["slope_rank_parity"] = {
            arm: _rank_parity(curves[arm], curves[scaled], report["arms"][arm], report["arms"][scaled], kind="SLOPE")
            for arm, scaled in SLOPE_ARMS.items()
        }
    return report


def score_scope(labels, reference, eta, offsets, *, slope_fit=None, blend_fit=None, lead_fit=None):
    """Score the fixed arms along with supplied frozen calibrations."""
    issue, tables, shifts = _inputs(labels, reference, eta, offsets)
    geometry = _slope_geometry(slope_fit, shifts) if slope_fit is not None else None
    blend = _blend_geometry(blend_fit, slope_fit) if blend_fit is not None else None
    arms = ALL_BLEND_ARMS if blend is not None else ALL_SLOPE_ARMS if geometry is not None else ARMS
    if lead_fit is not None:
        weights = _lead_weights(lead_fit, blend_fit)
        blend = (*blend, weights)
        arms = ALL_LEAD_BLEND_ARMS
    states = score.prior.own_state(labels, TF_INDEX)
    known = labels["state_activity_known"][:, TF_INDEX]
    active = labels["state_activity"][:, TF_INDEX]
    _need(not np.any(active & ~known) and not np.any(known & (labels["endpoint_source_rows"] < 0)),
          "EXACT_QUIET_ACTIVITY_SUPPORT")
    positive = ~active
    counts = np.count_nonzero(known, axis=0)
    positives = np.count_nonzero(known & positive, axis=0)
    prefix, own_table = (table[TF_INDEX] for table in tables)
    sums = np.zeros((len(arms), 3, len(HORIZONS)), dtype=np.float64)
    native_logits = {arm: np.empty(len(issue), dtype=np.float64) for arm in arms}

    for first in range(0, len(issue), score.prior.CHUNK):
        take = slice(first, min(first + score.prior.CHUNK, len(issue)))
        keep, y = known[take], positive[take]
        own = own_table[states[take]]
        native = own + eta[take, None]
        offset_own, offset_native = own + shifts["own_state"], native + shifts["native"]
        curves = (np.broadcast_to(prefix, keep.shape), own, native, offset_own, offset_native)
        if geometry is not None:
            anchors, slopes = geometry
            slope_state = slopes["own_state"] * (offset_own - anchors) + anchors
            slope_native = slopes["native"] * (offset_native - anchors) + anchors
            curves += (slope_state, slope_native)
            if blend is not None:
                delta = slope_native - slope_state
                curves += tuple(_blend_logits(slope_state, slope_native, delta, weight) for weight in blend)
        for j, (arm, z) in enumerate(zip(arms, curves)):
            _need(np.isfinite(z).all(), "FINITE_QUIET_LOGITS:" + arm)
            native_logits[arm][take] = z[:, NATIVE]
            safe = np.where(keep, z, 0.0)
            p = _probability(safe)
            for k, value in enumerate((np.logaddexp(0.0, np.where(y, -safe, safe)), np.square(p - y), p)):
                sums[j, k] += np.sum(value, axis=0, where=keep)

    leads = {str(lead): _proper_report(int(counts[h]), int(positives[h]), len(issue), sums[:, :, h], arms)
             for h, lead in enumerate(HORIZONS)}
    pooled = _proper_report(int(counts.sum()), int(positives.sum()), len(issue) * len(HORIZONS), sums.sum(axis=2), arms)
    native = _rank_report(native_logits, known[:, NATIVE], positive[:, NATIVE])
    _need(native["support"] == leads[str(NATIVE_LEAD)]["support"], "MATCHED_NATIVE_SUPPORT")
    mode = labels["current_direction_known"][:, TF_INDEX]
    up = labels["current_up"][:, TF_INDEX]
    native["by_issue_mode"] = {
        side: _rank_report({arm: z[take] for arm, z in native_logits.items()},
                           known[take, NATIVE], positive[take, NATIVE])
        for side, take in (("UP", mode & up), ("DOWN", mode & ~up), ("UNKNOWN", ~mode))
    }
    return {"rows": len(issue), "first_issue_ns": int(issue[0]), "last_issue_ns": int(issue[-1]),
            "QUIET": {"pooled": pooled, "by_lead_minutes": leads, "native_query": native}}


def _same_sum(a, b):
    return a is b is None or (a is not None and b is not None and np.isclose(a, b, rtol=1e-11, atol=1e-10))


def verify_archived(report, archived_quiet):
    """Verify the unchanged fixed arms against the original M15 QUIET score."""
    quiet = report["QUIET"]
    leads = quiet["by_lead_minutes"]
    expected = archived_quiet["by_lead_minutes"]
    _need(set(leads) == set(expected) == {str(lead) for lead in HORIZONS}, "EXACT_ARCHIVED_LEADS")
    branch = tuple(zip(FIXED, score.ARMS))
    checks = 0
    for name, actual, archived in (
        ("pooled", quiet["pooled"], archived_quiet["pooled"]),
        *((lead, value, expected[lead]) for lead, value in leads.items()),
    ):
        _need(actual["support"] == archived["support"], "ARCHIVED_PROPER_SUPPORT:" + name)
        for arm, original in branch:
            for metric in PROPER:
                field = metric + "_sum"
                _need(_same_sum(actual["arms"][arm][field], archived["arms"][original][field]),
                      "ARCHIVED_PROPER_SUM:" + name + ":" + arm + ":" + field)
                checks += 1
    native, old = quiet["native_query"], archived_quiet["native_query"]
    _need(native["support"] == old["support"], "ARCHIVED_NATIVE_SUPPORT")
    for arm, original in branch:
        for metric in RANK:
            _need(native["arms"][arm][metric] == old["arms"][original][metric],
                  "ARCHIVED_NATIVE_RANK:" + arm + ":" + metric)
            checks += 1
    return checks


def _verify_calibration_archived(report, archived, arms, parity_keys, kind):
    actual = report["QUIET"]
    old = archived
    tag = "ARCHIVED_" + kind
    if "QUIET" in old:
        _need(all(report[key] == old[key] for key in ("rows", "first_issue_ns", "last_issue_ns")),
              tag + "_SCOPE")
        old = old["QUIET"]
    leads, old_leads = actual["by_lead_minutes"], old["by_lead_minutes"]
    _need(set(leads) == set(old_leads) == {str(lead) for lead in HORIZONS}, tag + "_LEADS")
    proper_fields = ("NLL", "Brier", "NLL_sum", "Brier_sum", "probability_sum", "mean_probability")
    exact_fields = (*RANK, "confusion_true_by_prediction_with_unresolved")
    checks = 0

    def compare(new, saved, scope, ranked):
        _need(new["support"] == saved["support"] and set(saved["arms"]) == set(arms),
              tag + "_SUPPORT:" + scope)
        for arm in arms:
            a, b = new["arms"][arm], saved["arms"][arm]
            for field in proper_fields:
                _need(_same_sum(a[field], b[field]), tag + "_PROPER:" + scope + ":" + arm + ":" + field)
            if ranked:
                for field in exact_fields:
                    _need(a[field] == b[field], tag + "_RANK:" + scope + ":" + arm + ":" + field)
        if ranked:
            _need(all(new[key] == saved[key] for key in parity_keys), tag + "_TIES:" + scope)
        return len(arms) * (len(proper_fields) + (len(exact_fields) if ranked else 0))

    checks += compare(actual["pooled"], old["pooled"], "pooled", False)
    for lead in leads:
        checks += compare(leads[lead], old_leads[lead], lead, False)
    native, old_native = actual["native_query"], old["native_query"]
    checks += compare(native, old_native, "native", True)
    for side in ("UP", "DOWN", "UNKNOWN"):
        checks += compare(native["by_issue_mode"][side], old_native["by_issue_mode"][side], "native_" + side, True)
    return checks


def verify_offset_archived(report, archived_offset_report):
    """Check every original arm against the completed offset-only replay."""
    return _verify_calibration_archived(report, archived_offset_report, ARMS, ("offset_rank_parity",), "OFFSET")


def verify_slope_archived(report, archived_slope_report):
    """Check all seven immutable arms and their native rank diagnostics."""
    return _verify_calibration_archived(report, archived_slope_report, ALL_SLOPE_ARMS,
                                        ("offset_rank_parity", "slope_rank_parity"), "SLOPE")


def verify_blend_archived(report, archived_band_report):
    """Check all nine immutable arms and their native rank diagnostics."""
    return _verify_calibration_archived(report, archived_band_report, ALL_BLEND_ARMS,
                                        ("offset_rank_parity", "slope_rank_parity"), "BLEND")


def _gains(group, ref, candidate_arm, metrics, *, lower_better):
    full, candidate = group["arms"][ref], group["arms"][candidate_arm]
    values = {}
    for name in metrics:
        a, b = full[name], candidate[name]
        values[name] = None if a is None or b is None else (a - b if lower_better else b - a)
    return {"gain": values, "pass": all(value is not None and value > 0 for value in values.values())}


def _match_pooled(months, combined, arms):
    _need(combined["rows"] == sum(month["rows"] for month in months.values())
          and combined["first_issue_ns"] == months[MONTHS[0]]["first_issue_ns"]
          and combined["last_issue_ns"] == months[MONTHS[-1]]["last_issue_ns"], "EXACT_POOLED_ROWS")
    for month, report in months.items():
        first, last = np.asarray([report["first_issue_ns"], report["last_issue_ns"]]).astype(
            "datetime64[ns]").astype("datetime64[M]")
        upper = int((first + np.timedelta64(1, "M")).astype("datetime64[ns]").astype(np.int64))
        _need(str(first) == str(last) == month and report["last_issue_ns"] + score.LEADS_NS[-1] < upper,
              "EXACT_MATURE_MONTH_CLOCK:" + month)
    for scope in SCOPES:
        total = combined["QUIET"][scope]
        parts = [month["QUIET"][scope] for month in months.values()]
        _need(total["support"] == {key: sum(part["support"][key] for part in parts) for key in total["support"]},
              "EXACT_POOLED_SUPPORT:" + scope)
        for arm in arms:
            for field in ("NLL_sum", "Brier_sum", "probability_sum"):
                values = [part["arms"][arm][field] for part in parts]
                value = sum(x for x in values if x is not None) if any(x is not None for x in values) else None
                _need(_same_sum(total["arms"][arm][field], value), "EXACT_POOLED_SUM:" + scope + ":" + arm + ":" + field)


def _development_gate(month_reports, pooled_report, candidate, proper_refs, rank_refs, arms):
    _need(set(month_reports) == set(MONTHS), "EXACT_FIVE_DEVELOPMENT_MONTHS")
    _match_pooled(month_reports, pooled_report, arms)
    combined = pooled_report["QUIET"]
    proper = {}
    for scope in SCOPES:
        proper[scope] = {}
        for ref in proper_refs:
            tests = {month: _gains(month_reports[month]["QUIET"][scope], ref, candidate, PROPER, lower_better=True)
                     for month in MONTHS}
            overall = _gains(combined[scope], ref, candidate, PROPER, lower_better=True)
            passed = sum(row["pass"] for row in tests.values())
            proper[scope][ref] = {"pooled": overall, "months": tests, "months_passed": passed,
                                  "pass": overall["pass"] and passed >= MINIMUM_MONTHS}
    native = combined["native_query"]
    rank_groups = {"pooled": native, **{side: native["by_issue_mode"][side] for side in ("UP", "DOWN")}}
    rank = {name: {ref: _gains(group, ref, candidate, RANK, lower_better=False) for ref in rank_refs}
            for name, group in rank_groups.items()}
    proper_pass = all(ref["pass"] for scope in proper.values() for ref in scope.values())
    rank_pass = all(ref["pass"] for group in rank.values() for ref in group.values())
    return {"qualified": proper_pass and rank_pass, "proper_pass": proper_pass, "rank_pass": rank_pass,
            "minimum_months": MINIMUM_MONTHS, "proper": proper, "rank": rank, "test_data_used": False}


def development_gate(month_reports, pooled_report):
    """Apply the predeclared proper-score and native rank gates for offsets."""
    return _development_gate(month_reports, pooled_report, "offset_native", PROPER_REFERENCES, RANK_REFERENCES, ARMS)


def slope_development_gate(month_reports, pooled_report):
    """Apply the predeclared gates for slopes on the unchanged offsets."""
    return _development_gate(month_reports, pooled_report, "slope_native",
                             (*ARMS, "slope_own_state"), (*FIXED[:2], "slope_own_state"), ALL_SLOPE_ARMS)


def blend_development_gate(month_reports, pooled_report):
    """Apply the predeclared full-domain and native gates to the band blend."""
    return _development_gate(month_reports, pooled_report, "band_blend",
                             (*ALL_SLOPE_ARMS, "global_blend"), (*FIXED[:2], "slope_own_state"), ALL_BLEND_ARMS)


def lead_blend_development_gate(month_reports, pooled_report):
    """Apply the full-domain and native gates to the per-lead blend."""
    return _development_gate(month_reports, pooled_report, "lead_blend",
                             ALL_BLEND_ARMS, (*FIXED[:2], "slope_own_state"), ALL_LEAD_BLEND_ARMS)
