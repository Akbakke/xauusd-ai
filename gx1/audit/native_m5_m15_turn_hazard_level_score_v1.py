"""Matched M15 first-turn scores for frozen shared and starting-side hazard levels."""

import numpy as np

from gx1.audit import native_m5_turn_m15_block_score_v1 as block
from gx1.audit import native_m5_turn_quiet_readout_score_v1 as score


SOURCE = "gx1/audit/native_m5_m15_turn_hazard_level_score_v1.py"
SCORE_KEYS = block.SCORE_KEYS
TF = block.TIMEFRAME
TF_INDEX = block.TF_INDEX
HORIZONS = score.HORIZONS
NATIVE = block.NATIVE
NATIVE_LEAD = score.NATIVE_LEADS[TF]
MONTHS = tuple(f"2026-{i:02d}" for i in range(1, 6))
MINIMUM_MONTHS = 3
RAW = ("prefix_prior", "own_state", "native")
ARMS = (*RAW, "shared_own_state", "shared_native", "side_own_state", "side_native")
CDF_ARMS = tuple("cdf_" + name for name in ARMS[len(RAW):])
ALL_CDF_ARMS = (*ARMS, *CDF_ARMS)
PROPER_REFS = (*RAW, "shared_native", "side_own_state")
NATIVE_REFS = ("prefix_prior", "own_state", "side_own_state")
PROPER = ("NLL", "Brier")
RANK = ("AUC", "positive_AP", "negative_AP")
SCOPES = ("pooled", "native_query")


def _need(ok, label):
    if not ok:
        raise ValueError("M15_TURN_HAZARD_LEVEL_SCORE_" + label)


def _validate_shifts(shifts, field):
    _need(set(shifts) == {"own_state", "native"} and all(
        set(cell) == {"shared", "UP", "DOWN"}
        and all(type(value) is float and np.isfinite(value) for value in cell.values())
        for cell in shifts.values()), field)


def _inputs(labels, reference, eta, shifts):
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
    _need(source[0] >= 0 and np.all(source[1:] > source[:-1])
          and np.array_equal(labels["issue_direction_known"], labels["current_direction_known"]),
          "EXACT_SOURCE_AND_ISSUE_MODE_AXES")
    _need(isinstance(eta, np.ndarray) and eta.dtype == np.float64 and eta.shape == issue.shape
          and np.isfinite(eta).all(), "FINITE_FROZEN_TURN_RESIDUAL")
    _validate_shifts(shifts, "EXACT_FINITE_SHARED_AND_SIDE_SHIFTS")
    _need(tuple(reference["timeframes"]) == score.TIMEFRAMES
          and tuple(reference["horizons_minutes"]) == HORIZONS
          and tuple(reference["state_axis"]) == score.prior.STATE_AXIS, "EXACT_FROZEN_REFERENCE_AXES")
    shape = (len(score.TIMEFRAMES), len(HORIZONS))
    head = reference["turn_hazard"]
    prefix = score.existing._logits(head["global"], "logit", shape).astype(np.float64)[TF_INDEX]
    own = score.existing._logits(head["by_state"], "logit",
                                 (shape[0], len(score.prior.STATE_AXIS), shape[1])).astype(np.float64)[TF_INDEX]
    return issue, prefix, own


def _shift_vectors(shifts, mode, up):
    shared = {arm: np.where(mode, cell["shared"], 0.0) for arm, cell in shifts.items()}
    side = {arm: np.where(mode, np.where(up, cell["UP"], cell["DOWN"]), 0.0)
            for arm, cell in shifts.items()}
    return shared, side


def _shifted_etas(eta, shared, side, rows):
    return (shared["own_state"][rows], eta[rows] + shared["native"][rows],
            side["own_state"][rows], eta[rows] + side["native"][rows])


def _proper_report(totals, rows, unknown_mode, arms):
    def report(known, positive, nll, brier, rows, unknown_mode):
        return {"support": block._support(rows, known, positive, unknown_mode),
                "arms": {arm: score._proper(known, a, b) for arm, a, b in zip(arms, nll, brier)}}

    leads = {
        str(lead): report(int(totals["known"][i]), int(totals["positive"][i]),
                          totals["nll"][:, i], totals["brier"][:, i], rows, unknown_mode)
        for i, lead in enumerate(HORIZONS)
    }
    width = len(HORIZONS)
    pooled = report(int(totals["known"].sum()), int(totals["positive"].sum()), totals["nll"].sum(axis=1),
                    totals["brier"].sum(axis=1), rows * width, unknown_mode * width)
    return leads, pooled


def score_scope(labels, reference, eta, shifts, *, cdf_shifts=None):
    """Score one exact cohort, optionally including frozen CDF-fit offsets."""
    issue, prefix, own = _inputs(labels, reference, eta, shifts)
    codes = score.prior.own_state(labels, TF_INDEX)
    mode, observed, event, _, through = score._event_vector(labels, TF_INDEX, issue)
    up = labels["current_up"][:, TF_INDEX]
    shared, side = _shift_vectors(shifts, mode, up)
    cdf_vectors = None
    if cdf_shifts is not None:
        _validate_shifts(cdf_shifts, "EXACT_FINITE_CDF_SHARED_AND_SIDE_SHIFTS")
        cdf_vectors = _shift_vectors(cdf_shifts, mode, up)
    arms = ALL_CDF_ARMS if cdf_vectors is not None else ARMS
    curve = score.loss.turn_curve_logits
    global_curve = curve(np.zeros(1, dtype=np.float64), np.zeros(1, dtype=np.int8), np.broadcast_to(prefix, own.shape))
    totals = score._empty_totals()
    for field in ("nll", "brier"):
        totals[field] = np.zeros((len(arms), len(HORIZONS)), dtype=np.float64)
    native_logits = {arm: np.empty(len(issue), dtype=np.float64) for arm in arms}
    for start in range(0, len(issue), score.prior.CHUNK):
        take = slice(start, min(start + score.prior.CHUNK, len(issue)))
        known, hit = score._first_turn_known(issue[take, None], score.LEADS_NS, mode[take, None],
                                            observed[take, None], event[take, None], through[take, None])
        score._add_support(totals, known, hit)
        values = (None, np.zeros(len(codes[take]), dtype=np.float64), eta[take], *_shifted_etas(eta, shared, side, take))
        if cdf_vectors is not None:
            values += _shifted_etas(eta, *cdf_vectors, take)
        for j, (arm, z) in enumerate(zip(arms, values)):
            logits = (np.broadcast_to(global_curve, known.shape) if z is None else curve(z, codes[take], own))
            score._add_scores(totals, j, logits, known, hit)
            native_logits[arm][take] = logits[:, NATIVE]

    leads, pooled = _proper_report(totals, len(issue), int((~mode).sum()), arms)
    known, hit = score._first_turn_known(issue, score.LEADS_NS[NATIVE], mode, observed, event, through)
    native = score._rank_report(native_logits, known, hit)
    native["support"] = block._support(len(issue), int(known.sum()), int((known & hit).sum()), int((~mode).sum()))
    _need(native["support"] == leads[str(NATIVE_LEAD)]["support"], "MATCHED_NATIVE_SUPPORT")
    native["by_issue_mode"] = {
        name: score._rank_report({arm: z[take] for arm, z in native_logits.items()}, known[take], hit[take])
        for name, take in (("UP", mode & up), ("DOWN", mode & ~up), ("UNKNOWN", ~mode))
    }
    return {"rows": len(issue), "first_issue_ns": int(issue[0]), "last_issue_ns": int(issue[-1]),
            "first_turn": {"pooled": pooled, "by_lead_minutes": leads, "native_query": native}}


def _same_sum(a, b):
    return a is b is None or (a is not None and b is not None and np.isclose(a, b, rtol=1e-11, atol=1e-10))


def verify_archived(report, archived_first_turn):
    """Verify the original probabilities' proper scores, ranks, and support."""
    turn, old = report["first_turn"], archived_first_turn
    leads, old_leads = turn["by_lead_minutes"], old["by_lead_minutes"]
    _need(set(leads) == set(old_leads) == {str(lead) for lead in HORIZONS}, "ARCHIVED_LEADS")
    names = tuple(zip(RAW, score.ARMS))
    checks = 0
    for label, actual, archived in (
        ("pooled", turn["pooled"], old["pooled"]),
        *((lead, value, old_leads[lead]) for lead, value in leads.items()),
    ):
        _need(actual["support"] == archived["support"], "ARCHIVED_PROPER_SUPPORT:" + label)
        for arm, ancestor in names:
            for key in ("NLL_sum", "Brier_sum"):
                _need(_same_sum(actual["arms"][arm][key], archived["arms"][ancestor][key]),
                      "ARCHIVED_PROPER_SUM:" + label + ":" + arm + ":" + key)
                checks += 1
    native, original = turn["native_query"], old["native_query"]
    for label, actual, archived in (
        ("pooled", native, original),
        *((side, native["by_issue_mode"][side], original["by_issue_mode"][side]) for side in ("UP", "DOWN")),
    ):
        _need(actual["support"] == archived["support"], "ARCHIVED_NATIVE_SUPPORT:" + label)
        for arm, ancestor in names:
            for metric in RANK:
                _need(actual["arms"][arm][metric] == archived["arms"][ancestor][metric],
                      "ARCHIVED_NATIVE_RANK:" + label + ":" + arm + ":" + metric)
                checks += 1
    return checks


def verify_hazard_archived(report, archived_report):
    """Verify the seven immutable hazard-arm scores and native ranking metrics."""
    actual = report["first_turn"]
    old = archived_report
    if "first_turn" in old:
        _need(all(report[key] == old[key] for key in ("rows", "first_issue_ns", "last_issue_ns")),
              "ARCHIVED_HAZARD_SCOPE")
        old = old["first_turn"]
    leads, old_leads = actual["by_lead_minutes"], old["by_lead_minutes"]
    _need(set(leads) == set(old_leads) == {str(h) for h in HORIZONS}, "ARCHIVED_HAZARD_LEADS")
    proper = ("NLL", "Brier", "NLL_sum", "Brier_sum")
    ranked = (*RANK, "confusion_true_by_prediction_with_unresolved")

    def compare(new, archived, label, native):
        _need(new["support"] == archived["support"] and set(archived["arms"]) == set(ARMS),
              "ARCHIVED_HAZARD_SUPPORT:" + label)
        for arm in ARMS:
            a, b = new["arms"][arm], archived["arms"][arm]
            for key in proper:
                _need(_same_sum(a[key], b[key]), "ARCHIVED_HAZARD_PROPER:" + label + ":" + arm + ":" + key)
            if native:
                for key in ranked:
                    _need(a[key] == b[key], "ARCHIVED_HAZARD_RANK:" + label + ":" + arm + ":" + key)
        return len(ARMS) * (len(proper) + (len(ranked) if native else 0))

    checks = compare(actual["pooled"], old["pooled"], "pooled", False)
    checks += sum(compare(leads[lead], old_leads[lead], lead, False) for lead in leads)
    native, prior = actual["native_query"], old["native_query"]
    checks += compare(native, prior, "native", True)
    for side in ("UP", "DOWN", "UNKNOWN"):
        checks += compare(native["by_issue_mode"][side], prior["by_issue_mode"][side], "native_" + side, True)
    return checks


def _gains(group, ref, candidate_arm, metrics, *, lower_better):
    base, candidate = group["arms"][ref], group["arms"][candidate_arm]
    gains = {}
    for key in metrics:
        a, b = base[key], candidate[key]
        gains[key] = None if a is None or b is None else (a - b if lower_better else b - a)
    return {"gain": gains, "pass": all(value is not None and value > 0 for value in gains.values())}


def _groups(turn):
    native = turn["native_query"]
    return {**{scope: turn[scope] for scope in SCOPES}, **native["by_issue_mode"]}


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
    monthly_groups = [_groups(month["first_turn"]) for month in months.values()]
    for name, pooled in _groups(combined["first_turn"]).items():
        parts = [group[name] for group in monthly_groups]
        _need(pooled["support"] == {key: sum(part["support"][key] for part in parts) for key in pooled["support"]},
              "EXACT_POOLED_SUPPORT:" + name)
        for arm in arms:
            for field in ("NLL_sum", "Brier_sum"):
                terms = [part["arms"][arm][field] for part in parts if part["arms"][arm][field] is not None]
                _need(_same_sum(pooled["arms"][arm][field], sum(terms) if terms else None),
                      "EXACT_POOLED_SUM:" + name + ":" + arm + ":" + field)


def _development_gate(month_reports, pooled_report, candidate, proper_refs, native_refs, arms):
    _need(set(month_reports) == set(MONTHS), "EXACT_FIVE_DEVELOPMENT_MONTHS")
    _match_pooled(month_reports, pooled_report, arms)
    combined = pooled_report["first_turn"]
    proper = {}
    for scope in SCOPES:
        proper[scope] = {}
        for ref in proper_refs:
            tests = {month: _gains(month_reports[month]["first_turn"][scope], ref, candidate, PROPER, lower_better=True)
                     for month in MONTHS}
            full = _gains(combined[scope], ref, candidate, PROPER, lower_better=True)
            passed = sum(row["pass"] for row in tests.values())
            proper[scope][ref] = {"pooled": full, "months": tests, "months_passed": passed,
                                  "pass": full["pass"] and passed >= MINIMUM_MONTHS}
    native = combined["native_query"]
    groups = {"pooled": native, **{side: native["by_issue_mode"][side] for side in ("UP", "DOWN")}}
    native_proper = {name: {ref: _gains(group, ref, candidate, PROPER, lower_better=True) for ref in native_refs}
                     for name, group in groups.items()}
    rank = {name: {ref: _gains(group, ref, candidate, RANK, lower_better=False) for ref in native_refs}
            for name, group in groups.items()}
    proper_pass = (all(ref["pass"] for scope in proper.values() for ref in scope.values())
                   and all(ref["pass"] for group in native_proper.values() for ref in group.values()))
    rank_pass = all(ref["pass"] for group in rank.values() for ref in group.values())
    return {"qualified": proper_pass and rank_pass, "proper_pass": proper_pass, "rank_pass": rank_pass,
            "minimum_months": MINIMUM_MONTHS, "proper": proper, "native_proper": native_proper,
            "rank": rank, "test_data_used": False}


def development_gate(month_reports, pooled_report):
    """Apply the predeclared matched comparisons for hazard-fit controls."""
    return _development_gate(month_reports, pooled_report, "side_native", PROPER_REFS, NATIVE_REFS, ARMS)


def cdf_development_gate(month_reports, pooled_report):
    """Apply the predeclared matched comparisons for CDF-fit controls."""
    return _development_gate(month_reports, pooled_report, "cdf_side_native",
                             (*ARMS, "cdf_shared_native", "cdf_side_own_state"),
                             (*RAW[:2], "cdf_side_own_state"), ALL_CDF_ARMS)
