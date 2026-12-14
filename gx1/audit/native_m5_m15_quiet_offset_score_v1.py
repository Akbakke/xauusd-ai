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


def _probability(z):
    return np.exp(-np.logaddexp(0.0, -z))


def _proper_report(n, y, rows, sums):
    arms = {}
    for arm, (nll, brier, probability) in zip(ARMS, sums):
        arms[arm] = {**score._proper(n, nll, brier),
                     "probability_sum": float(probability) if n else None,
                     "mean_probability": float(probability / n) if n else None}
    return {"support": score._support(rows, n, y), "arms": arms}


def _rank_parity(frozen, adjusted, original_scores, adjusted_scores):
    order = np.argsort(frozen, kind="stable")
    left, right = frozen[order], adjusted[order]
    originally_distinct = left[1:] != left[:-1]
    adjusted_distinct = right[1:] != right[:-1]
    _need(np.all(right[1:] >= right[:-1]) and not np.any(~originally_distinct & adjusted_distinct),
          "OFFSET_CHANGED_STRICT_RANK")
    merged = int(np.count_nonzero(originally_distinct & ~adjusted_distinct))
    same = all(original_scores[k] == adjusted_scores[k] for k in RANK)
    _need(same or merged > 0, "OFFSET_CHANGED_RANK_METRICS_WITHOUT_NUMERIC_TIES")
    return {"strict_order_preserved": True, "merged_adjacent_score_boundaries": merged,
            "exact_rank_metrics": same}


def _rank_report(logits, known, positive):
    report = score._rank_report(logits, known, positive)
    curves = {arm: logits[arm][known] for arm in ARMS}
    n = report["support"]["known_count"]
    for arm, z in curves.items():
        total = float(_probability(z).sum()) if n else None
        report["arms"][arm].update(probability_sum=total, mean_probability=total / n if n else None)
    report["offset_rank_parity"] = {
        arm: _rank_parity(curves[arm], curves[shifted], report["arms"][arm], report["arms"][shifted])
        for arm, shifted in OFFSET_ARMS.items()
    }
    return report


def score_scope(labels, reference, eta, offsets):
    """Score the fixed arms on one month or the exact combined monthly rows."""
    issue, tables, shifts = _inputs(labels, reference, eta, offsets)
    states = score.prior.own_state(labels, TF_INDEX)
    known = labels["state_activity_known"][:, TF_INDEX]
    active = labels["state_activity"][:, TF_INDEX]
    _need(not np.any(active & ~known) and not np.any(known & (labels["endpoint_source_rows"] < 0)),
          "EXACT_QUIET_ACTIVITY_SUPPORT")
    positive = ~active
    counts = np.count_nonzero(known, axis=0)
    positives = np.count_nonzero(known & positive, axis=0)
    prefix, own_table = (table[TF_INDEX] for table in tables)
    sums = np.zeros((len(ARMS), 3, len(HORIZONS)), dtype=np.float64)
    native_logits = {arm: np.empty(len(issue), dtype=np.float64) for arm in ARMS}

    for first in range(0, len(issue), score.prior.CHUNK):
        take = slice(first, min(first + score.prior.CHUNK, len(issue)))
        keep, y = known[take], positive[take]
        own = own_table[states[take]]
        native = own + eta[take, None]
        curves = (np.broadcast_to(prefix, keep.shape), own, native,
                  own + shifts["own_state"], native + shifts["native"])
        for j, (arm, z) in enumerate(zip(ARMS, curves)):
            _need(np.isfinite(z).all(), "FINITE_QUIET_LOGITS:" + arm)
            native_logits[arm][take] = z[:, NATIVE]
            safe = np.where(keep, z, 0.0)
            p = _probability(safe)
            for k, value in enumerate((np.logaddexp(0.0, np.where(y, -safe, safe)), np.square(p - y), p)):
                sums[j, k] += np.sum(value, axis=0, where=keep)

    leads = {str(lead): _proper_report(int(counts[h]), int(positives[h]), len(issue), sums[:, :, h])
             for h, lead in enumerate(HORIZONS)}
    pooled = _proper_report(int(counts.sum()), int(positives.sum()), len(issue) * len(HORIZONS), sums.sum(axis=2))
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


def _gains(group, ref, metrics, *, lower_better):
    full, candidate = group["arms"][ref], group["arms"]["offset_native"]
    values = {}
    for name in metrics:
        a, b = full[name], candidate[name]
        values[name] = None if a is None or b is None else (a - b if lower_better else b - a)
    return {"gain": values, "pass": all(value is not None and value > 0 for value in values.values())}


def _match_pooled(months, combined):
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
        for arm in ARMS:
            for field in ("NLL_sum", "Brier_sum", "probability_sum"):
                values = [part["arms"][arm][field] for part in parts]
                value = sum(x for x in values if x is not None) if any(x is not None for x in values) else None
                _need(_same_sum(total["arms"][arm][field], value), "EXACT_POOLED_SUM:" + scope + ":" + arm + ":" + field)


def development_gate(month_reports, pooled_report):
    """Apply the predeclared joint proper-score and native-rank gates."""
    _need(set(month_reports) == set(MONTHS), "EXACT_FIVE_DEVELOPMENT_MONTHS")
    _match_pooled(month_reports, pooled_report)
    combined = pooled_report["QUIET"]
    proper = {}
    for scope in SCOPES:
        proper[scope] = {}
        for ref in PROPER_REFERENCES:
            tests = {month: _gains(month_reports[month]["QUIET"][scope], ref, PROPER, lower_better=True)
                     for month in MONTHS}
            overall = _gains(combined[scope], ref, PROPER, lower_better=True)
            passed = sum(row["pass"] for row in tests.values())
            proper[scope][ref] = {"pooled": overall, "months": tests, "months_passed": passed,
                                  "pass": overall["pass"] and passed >= MINIMUM_MONTHS}
    native = combined["native_query"]
    rank_groups = {"pooled": native, **{side: native["by_issue_mode"][side] for side in ("UP", "DOWN")}}
    rank = {name: {ref: _gains(group, ref, RANK, lower_better=False) for ref in RANK_REFERENCES}
            for name, group in rank_groups.items()}
    proper_pass = all(ref["pass"] for scope in proper.values() for ref in scope.values())
    rank_pass = all(ref["pass"] for group in rank.values() for ref in group.values())
    return {"qualified": proper_pass and rank_pass, "proper_pass": proper_pass, "rank_pass": rank_pass,
            "minimum_months": MINIMUM_MONTHS, "proper": proper, "rank": rank, "test_data_used": False}
