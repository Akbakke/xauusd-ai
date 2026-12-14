"""Matched M15 first-turn scores for frozen latent-block omissions."""

import numpy as np

from gx1.audit import native_m5_turn_quiet_loss_attribution_v1 as attribution
from gx1.audit import native_m5_turn_quiet_readout_score_v1 as score


TIMEFRAME = "M15"
TF_INDEX = score.TIMEFRAMES.index(TIMEFRAME)
HORIZONS = score.HORIZONS
NATIVE = HORIZONS.index(score.NATIVE_LEADS[TIMEFRAME])
FULL = "all"
CANDIDATES = (FULL, *(f"without_{tf}" for tf in score.TIMEFRAMES))
REFERENCES = score.ARMS[:-1]
ARMS = (*REFERENCES, *CANDIDATES)
SCORE_KEYS = tuple(
    key for key in score.SCORE_KEYS
    if key not in ("endpoint_source_rows", "state_activity", "state_activity_known")
)
METRICS = attribution.METRICS
COMPONENTS = (*attribution.COMPONENTS[:-1], "excess")


def _need(ok, name):
    if not ok:
        raise ValueError("TURN_M15_BLOCK_SCORE_" + name)


def _inputs(labels, reference, eta_by_arm):
    issue = labels["issue_ns"]
    _need(isinstance(issue, np.ndarray) and issue.dtype == np.int64 and issue.ndim == 1
          and len(issue) > 0 and issue[0] > 0 and np.all(issue[1:] > issue[:-1])
          and np.all(issue % score.prior.TICK_NS == 0)
          and issue[-1] <= np.iinfo(np.int64).max - score.LEADS_NS[-1], "EXACT_ISSUE_AXIS")
    first, last = issue[[0, -1]].astype("datetime64[ns]").astype("datetime64[M]")
    upper_ns = int((first + np.timedelta64(1, "M")).astype("datetime64[ns]").astype(np.int64))
    _need(first == last and issue[-1] + score.LEADS_NS[-1] < upper_ns, "SINGLE_MATURE_MONTH")
    axis = reference["fit_axis"]
    _need(axis["last_target_maturity_ns"] < axis["fit_cutoff_ns"] <= issue[0], "FROZEN_PREFIX")
    for key in SCORE_KEYS:
        score.existing._array(labels, key, score.targets._direction_path_shape(key, len(issue)),
                              score.targets.DIRECTION_PATH_ARRAY_DTYPES[key])
    source = labels["source_rows"]
    _need(source[0] >= 0 and np.all(source[1:] > source[:-1])
          and np.array_equal(labels["issue_direction_known"], labels["current_direction_known"]),
          "EXACT_SOURCE_AND_ISSUE_MODE_AXES")
    _need(set(eta_by_arm) == set(CANDIDATES), "EXACT_FROZEN_ARMS")
    for arm in CANDIDATES:
        eta = score.existing._array(eta_by_arm, arm, (len(issue),), np.float64)
        _need(np.isfinite(eta).all(), "FINITE_RESIDUAL:" + arm)
    return issue, score._reference_tables(reference)["turn_hazard"]


def _support(rows, n, y, unknown_mode):
    value = score._support(rows, n, y)
    _need(rows - n >= unknown_mode, "EXACT_CENSOR_SUPPORT")
    return {**value, "unknown_issue_mode_count": unknown_mode, "right_censored_count": rows - n - unknown_mode}


def _proper(n, totals):
    return {arm: score._proper(n, *totals[i]) for i, arm in enumerate(ARMS)}


def _attribution(n, parts):
    return {
        arm: {
            metric: {
                **{f"{piece}_sum": float(value) if n else None for piece, value in zip(COMPONENTS, totals)},
                **{piece: float(value / n) if n else None for piece, value in zip(COMPONENTS, totals)},
            }
            for metric, totals in zip(METRICS, parts[i])
        }
        for i, arm in enumerate(CANDIDATES)
    }


def _native_report(native_logits, known, hit, mode, up, support):
    report = score._rank_report(native_logits, known, hit)
    _need(all(report["support"][key] == support[key] for key in report["support"]), "NATIVE_SUPPORT_MATCH")
    report["support"] = support
    report["by_issue_mode"] = {}
    for side, take in (("DOWN", mode & ~up), ("UP", mode & up)):
        report["by_issue_mode"][side] = score._rank_report(
            {arm: z[take] for arm, z in native_logits.items()}, known[take], hit[take])
    return report


def score_month(labels, reference, eta_by_arm):
    """Score one frozen month, retaining shared masks across all eight arms."""
    issue, tables = _inputs(labels, reference, eta_by_arm)
    states = score.prior.own_state(labels, TF_INDEX)
    mode, observed, event, _, through = score._event_vector(labels, TF_INDEX, issue)
    known, hit = score._first_turn_known(issue[:, None], score.LEADS_NS, mode[:, None],
                                        observed[:, None], event[:, None], through[:, None])
    prefix, own = (table[TF_INDEX] for table in tables)
    state_codes = attribution.STATE_CODES
    state_curves = attribution._hazard_curves(np.zeros(len(state_codes)), state_codes, own)
    prefix_curve = attribution._hazard_curves(np.zeros(1), state_codes[:1],
                                             np.broadcast_to(prefix, own.shape))[0]
    native_logits = {arm: np.empty(len(issue), dtype=np.float64) for arm in ARMS}
    native_logits["prefix_prior"].fill(prefix_curve[NATIVE])
    native_logits["own_state"][:] = state_curves[states, NATIVE]
    totals = np.zeros((len(ARMS), len(METRICS), len(HORIZONS)), dtype=np.float64)
    parts = np.zeros((len(CANDIDATES), len(METRICS), len(COMPONENTS), len(HORIZONS)), dtype=np.float64)

    # Whole month/own-state centering for the loss decomposition. Curve math
    # inside the shared owner is chunked; only one arm's state is live at a time.
    for code in state_codes:
        rows = states == code
        known_cell, hit_cell = known[rows], hit[rows]
        for i, arm in enumerate(CANDIDATES):
            curve = attribution._hazard_curves(eta_by_arm[arm][rows], states[rows], own)
            native_logits[arm][rows] = curve[:, NATIVE]
            _, _, losses, decomposition = attribution._state_losses(
                curve, known_cell, hit_cell, (prefix_curve, state_curves[code]))
            if arm == FULL:
                totals[:len(REFERENCES)] += losses[:len(REFERENCES), :len(METRICS)]
            totals[len(REFERENCES) + i] += losses[-1, :len(METRICS)]
            parts[i] += decomposition[REFERENCES.index("own_state")]

    counts = np.count_nonzero(known, axis=0)
    positives = np.count_nonzero(known & hit, axis=0)
    unknown_mode = int(np.count_nonzero(~mode))
    by_lead = {
        str(lead): {
            "support": _support(len(issue), int(counts[h]), int(positives[h]), unknown_mode),
            "arms": _proper(int(counts[h]), totals[:, :, h]),
        }
        for h, lead in enumerate(HORIZONS)
    }
    total = int(counts.sum())
    pooled = {
        "support": _support(len(issue) * len(HORIZONS), total, int(positives.sum()), unknown_mode * len(HORIZONS)),
        "arms": _proper(total, totals.sum(axis=2)),
        "candidate_excess_vs_own_state": _attribution(total, parts.sum(axis=3)),
    }
    native = _native_report(native_logits, known[:, NATIVE], hit[:, NATIVE], mode,
                            labels["current_up"][:, TF_INDEX], by_lead[str(HORIZONS[NATIVE])]["support"])
    native["candidate_excess_vs_own_state"] = _attribution(int(counts[NATIVE]), parts[:, :, :, NATIVE])
    return {"rows": len(issue), "first_turn": {"pooled": pooled, "by_lead_minutes": by_lead, "native_query": native}}


def verify_archived(report, archived_first_turn):
    """Verify original support and scores before interpreting any omission."""
    turn = report["first_turn"]
    leads = turn["by_lead_minutes"]
    expected = archived_first_turn["by_lead_minutes"]
    _need(set(leads) == set(expected) == {str(lead) for lead in HORIZONS}, "ARCHIVED_LEADS")
    arm_names = tuple(zip((*REFERENCES, FULL), score.ARMS))
    checks = 0
    for name, new, old in (
        ("pooled", turn["pooled"], archived_first_turn["pooled"]),
        *((lead, value, expected[lead]) for lead, value in leads.items()),
    ):
        _need(new["support"] == old["support"], "ARCHIVED_PROPER_SUPPORT:" + name)
        for actual_arm, old_arm in arm_names:
            for metric in METRICS:
                field = metric + "_sum"
                a, b = new["arms"][actual_arm][field], old["arms"][old_arm][field]
                _need((a is b is None) or (a is not None and b is not None
                                           and np.isclose(a, b, rtol=1e-11, atol=1e-10)),
                      "ARCHIVED_PROPER_SUM:" + name + ":" + actual_arm + ":" + field)
                checks += 1

    native, old_native = turn["native_query"], archived_first_turn["native_query"]
    for name, new, old in (
        ("pooled", native, old_native),
        *((side, native["by_issue_mode"][side], old_native["by_issue_mode"][side]) for side in ("UP", "DOWN")),
    ):
        _need(new["support"] == old["support"], "ARCHIVED_NATIVE_SUPPORT:" + name)
        for actual_arm, old_arm in arm_names:
            for metric in ("AUC", "positive_AP", "negative_AP"):
                _need(new["arms"][actual_arm][metric] == old["arms"][old_arm][metric],
                      "ARCHIVED_NATIVE_RANK:" + name + ":" + actual_arm + ":" + metric)
                checks += 1
    return checks
