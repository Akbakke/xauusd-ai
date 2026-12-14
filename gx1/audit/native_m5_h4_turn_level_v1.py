"""Calibrate the frozen H4 +240 event probability on mature held 2025 forecasts."""

import numpy as np

from gx1.audit import native_m5_h4_probability_calibration_v1 as affine
from gx1.audit import native_m5_h4_turn_week_rank_v1 as replay
from gx1.audit import native_m5_m15_quiet_offset_score_v1 as ranks
from gx1.utils.artifact_primitives_v1 import canonical_json_sha256


SCHEMA = "gx1_native_m5_h4_turn_level_v1"
LABEL_KEYS = replay.LABEL_KEYS
turn, later = replay.turn, replay.later
FIT_START = int(np.datetime64("2025-01-01", "ns").astype(np.int64))
FIT_STOP = later.MONTH_EDGES[0]
MATURITY_NS = int(turn.LEADS_NS[-1])
RAW_ARMS = ("candidate", "own_state")
CANDIDATE = "candidate_affine"
REFERENCES = ("own_state_affine", "prefix_prior")
PROPER = ("NLL", "Brier")
RANK = ("AUC", "positive_AP", "negative_AP")
STARTS = {"DOWN": 0, "UP": 1}
CALIBRATION_LAW = {
    "target": "H4 first confirmed turn by +240 minutes",
    "objective": "Mean Bernoulli log loss on known outcomes from mature 2025 OOF forecasts",
    "fit_start_ns": FIT_START,
    "fit_stop_exclusive_ns": FIT_STOP,
    "common_maturity_ns": MATURITY_NS,
    "maps": affine.contract()["maps"],
    "positive_slope_required": True,
    "root_tolerance": affine.ROOT_TOL,
    "gradient_tolerance": affine.GRAD_TOL,
    "max_iterations": affine.MAX_ITER,
}


def _need(ok, reason):
    if not ok:
        raise ValueError("H4_TURN_LEVEL_" + reason)


def _history_axis(labels, eta, reference):
    _need(isinstance(labels, dict) and set(labels) == set(LABEL_KEYS), "EXACT_HISTORY_LABEL_KEYS")
    issue = labels["issue_ns"]
    _need(isinstance(issue, np.ndarray) and issue.dtype == np.int64 and issue.ndim == 1 and len(issue)
          and FIT_START <= issue[0] <= issue[-1] < FIT_STOP - MATURITY_NS
          and np.all(issue[1:] > issue[:-1]) and np.all(issue % turn.prior.TICK_NS == 0), "EXACT_MATURE_2025_OOF_AXIS")
    for key in LABEL_KEYS:
        turn.existing._array(labels, key, turn.targets._direction_path_shape(key, len(issue)),
                             turn.targets.DIRECTION_PATH_ARRAY_DTYPES[key])
    source = labels["source_rows"]
    _need(source[0] >= 0 and np.all(source[1:] > source[:-1]), "EXACT_SOURCE_AXIS")
    _need(isinstance(eta, np.ndarray) and eta.dtype == np.float64 and eta.shape == issue.shape
          and np.isfinite(eta).all(), "EXACT_FINITE_H4_TURN_RESIDUAL")
    axis = reference["fit_axis"]
    _need(axis["last_target_maturity_ns"] < axis["fit_cutoff_ns"] == FIT_START, "EXACT_FROZEN_2025_VINTAGE")
    return issue


def _forecasts(labels, issue, eta, reference):
    mode, observed, event_ns, event_ids, through = turn._event_vector(labels, replay.TF_INDEX, issue)
    up = labels["current_up"][:, replay.TF_INDEX]
    _need(np.array_equal(mode, labels["current_direction_known"][:, replay.TF_INDEX])
          and not np.any(up & ~mode), "EXACT_CURRENT_DIRECTION")
    start = np.where(mode, up.astype(np.int8), np.int8(-1))
    states = turn.prior.own_state(labels, replay.TF_INDEX)
    known, hit = turn._first_turn_known(issue, turn.LEADS_NS[replay.LEAD_INDEX], mode, observed, event_ns, through)
    return {"issue": issue, "start": start, "known": known, "hit": hit, "event": (observed, event_ns, event_ids),
            "raw": replay._logits(states, eta, mode, reference)}


def _verify_archive(section, selected, context, series):
    archived = section["timeframes"][replay.TIMEFRAME]["first_turn"]["native_query"]
    checked, _ = replay._scope(
        archived, selected, context, series["issue"], series["start"], (series["known"], series["hit"]),
        series["event"], series["raw"],
    )
    return archived, checked


def _map_valid(parameters):
    level, mapped = parameters[affine.LEVEL], parameters[affine.AFFINE]
    _need(all(np.isfinite(v) for k, v in level.items() if k != "ranking_flat_at_boundary")
          and all(np.isfinite(v) for k, v in mapped.items() if k != "ranking_flat_at_boundary")
          and mapped["ranking_flat_at_boundary"] is False
          and mapped["scale"] > 0.0 and mapped["slope_on_standardized_logit"] > 0.0
          and mapped["slope_on_raw_logit"] == mapped["slope_on_standardized_logit"] / mapped["scale"]
          and 0.0 <= level["projected_gradient_inf_norm"] <= affine.GRAD_TOL
          and 0.0 <= mapped["projected_gradient_inf_norm"] <= affine.GRAD_TOL, "POSITIVE_CERTIFIED_AFFINE")


def _maps(raw, maps, mode):
    output = dict(raw)
    for arm, parameters in maps.items():
        _map_valid(parameters)
        original = raw[arm][mode]
        adjusted = affine._adjust(original, parameters)
        for key, suffix in ((affine.LEVEL, "intercept"), (affine.AFFINE, "affine")):
            shifted = adjusted[key]
            _need(np.isfinite(shifted).all(), "FINITE_ADJUSTED_LOGITS")
            missing_rank = dict.fromkeys(RANK)
            parity = ranks._rank_parity(original, shifted, missing_rank, missing_rank, kind="H4_TURN_LEVEL")
            _need(parity["merged_adjacent_score_boundaries"] == 0, "EXACT_FINITE_PROJECTION_TIES:" + arm)
            z = np.full_like(raw[arm], np.nan)
            z[mode] = shifted
            output[f"{arm}_{suffix}"] = z
    return output


def _verify_ranks(logits, report):
    witness = {}
    for arm in RAW_ARMS:
        witness[arm] = {}
        for suffix in ("intercept", "affine"):
            name = f"{arm}_{suffix}"
            check = ranks._rank_parity(logits[arm], logits[name], report[arm], report[name], kind="H4_TURN_LEVEL")
            _need(check["merged_adjacent_score_boundaries"] == 0 and check["exact_rank_metrics"],
                  "EXACT_FINITE_RANK_AND_TIES:" + name)
            witness[arm][suffix] = check
    return witness


def _period(series, logits, selected, archived):
    groups = {"all": selected, **{name: selected & (series["start"] == value) for name, value in STARTS.items()}}
    results = {}
    for name, use in groups.items():
        known, hit = series["known"][use], series["hit"][use]
        values = {arm: z[use] for arm, z in logits.items()}
        report = turn._rank_report(values, known, hit)
        expected = archived if name == "all" else archived["by_issue_mode"][name]
        report["support"] = expected["support"]
        report["observed_fraction"] = float(hit[known].mean()) if known.any() else None
        scored_z = {arm: z[known] for arm, z in values.items()}
        for arm, z in scored_z.items():
            report["arms"][arm]["mean_probability"] = float(np.exp(-np.logaddexp(0.0, -z)).mean()) if len(z) else None
        report["rank_parity"] = _verify_ranks(scored_z, report["arms"])
        results[name] = report
    return {**results["all"], "by_issue_mode": {name: results[name] for name in STARTS},
            "event_universe": archived["event_universe"]}


def fit_2025(labels, eta, reference, archived_history):
    """Fit exactly one positive affine map and its nested intercept per frozen arm."""
    issue = _history_axis(labels, eta, reference)
    series = _forecasts(labels, issue, eta, reference)
    take = np.ones(len(issue), dtype=np.bool_)
    archived, checks = _verify_archive(archived_history, take, "2025", series)
    known, hits = series["known"], series["hit"]
    y = hits[known]
    _need(y.any() and (~y).any(), "BOTH_KNOWN_2025_CLASSES")
    maps = {}
    for arm in RAW_ARMS:
        fit = affine._fit(issue[known], y, series["raw"][arm][known])
        _need(fit["converged"] is True, "F64_MAP_CONVERGENCE")
        maps[arm] = {key: fit[key] for key in (affine.LEVEL, affine.AFFINE, "fit_NLL")}
        _map_valid(maps[arm])
    adjusted = _maps(series["raw"], maps, series["start"] != -1)
    digest = turn.prior.state_owner.digest
    doc = {
        "schema_version": SCHEMA, "timeframe": replay.TIMEFRAME, "lead_minutes": replay.LEAD_MINUTES,
        "frozen_vintage": "2025", "reference_sha256": canonical_json_sha256(reference),
        "calibration_law_sha256": canonical_json_sha256(CALIBRATION_LAW),
        "archive_native_query_sha256": canonical_json_sha256(archived),
        "fit_axis": {"rows": len(issue), "cutoff_ns": FIT_START, "upper_exclusive_ns": FIT_STOP,
                     "first_issue_ns": int(issue[0]), "last_issue_ns": int(issue[-1]),
                     "issue_ns_sha256": digest(issue), "source_rows_sha256": digest(labels["source_rows"]),
                     "known_mask_sha256": digest(known), "hit_mask_sha256": digest(hits),
                     "raw_logit_sha256_by_arm": {arm: digest(z[known]) for arm, z in series["raw"].items()}},
        "archive_checks": checks, "maps": maps, "fit": _period(series, adjusted, take, archived),
    }
    return {**doc, "fit_sha256": canonical_json_sha256(doc)}


def _wins(report, ref, metric_keys):
    candidate, reference = (report["arms"][arm] for arm in (CANDIDATE, ref))
    return all(candidate[key] is not None and reference[key] is not None and (
        candidate[key] < reference[key] if key in PROPER else candidate[key] > reference[key]
    ) for key in metric_keys)


def _decision(pooled, monthly):
    wins_raw = [name for name, report in monthly.items() if _wins(report, "candidate", PROPER)]
    raw = {"pooled_proper": _wins(pooled, "candidate", PROPER), "months_both_proper": wins_raw}
    raw["passes"] = raw["pooled_proper"] and len(wins_raw) >= 3
    comparisons = {}
    for ref in REFERENCES:
        pooled_pass = {"all": _wins(pooled, ref, (*PROPER, *RANK)),
                       **{start: _wins(pooled["by_issue_mode"][start], ref, (*PROPER, *RANK)) for start in STARTS}}
        monthly_pass = {
            name: {"all": _wins(data, ref, PROPER),
                   **{start: _wins(data["by_issue_mode"][start], ref, PROPER) for start in STARTS}}
            for name, data in monthly.items()
        }
        wins = [month for month, scopes in monthly_pass.items() if all(scopes.values())]
        comparisons[ref] = {"pooled_proper_and_rank": pooled_pass, "monthly_proper": monthly_pass,
                            "months_both_proper_all_and_both_starts": wins,
                            "passes": all(pooled_pass.values()) and len(wins) >= 3}
    return {"vs_raw_candidate": raw, "references": comparisons,
            "passes": raw["passes"] and all(ref["passes"] for ref in comparisons.values())}


def score_later(labels, months, eta, reference, frozen, archived_later):
    """Apply the already frozen parameters after reproducing the January–May archive."""
    _need(frozen["schema_version"] == SCHEMA and frozen["timeframe"] == replay.TIMEFRAME
          and frozen["lead_minutes"] == replay.LEAD_MINUTES and frozen["frozen_vintage"] == "2025"
          and frozen["reference_sha256"] == canonical_json_sha256(reference)
          and frozen["calibration_law_sha256"] == canonical_json_sha256(CALIBRATION_LAW)
          and frozen["fit_sha256"] == canonical_json_sha256({k: v for k, v in frozen.items() if k != "fit_sha256"})
          and set(frozen["maps"]) == set(RAW_ARMS), "EXACT_FROZEN_H4_MAP")
    issue = replay._axes(labels, months, eta, reference)
    series = _forecasts(labels, issue, eta, reference)
    logits = _maps(series["raw"], frozen["maps"], series["start"] != -1)
    _need(set(archived_later["months"]) == set(later.MONTHS), "EXACT_ARCHIVED_MONTHS")
    take = np.ones(len(issue), dtype=np.bool_)
    archived, checks = _verify_archive(archived_later["pooled"], take, "pooled", series)
    pooled = _period(series, logits, take, archived)
    monthly = {}
    for j, name in enumerate(later.MONTHS, 1):
        take = months == j
        archived, checked = _verify_archive(archived_later["months"][name], take, name, series)
        checks += checked
        monthly[name] = _period(series, logits, take, archived)
    return {"schema_version": SCHEMA, "fit_sha256": frozen["fit_sha256"], "timeframe": replay.TIMEFRAME,
            "lead_minutes": replay.LEAD_MINUTES, "archive_checks": checks,
            "pooled": pooled, "monthly": monthly, "decision": _decision(pooled, monthly)}
