"""Fit and score two explicitly nested H4 maps on an identical frozen forecast vintage."""

import hashlib

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit

from gx1.audit import native_m5_five_tf_context_interaction_v1 as archive
from gx1.audit import native_m5_five_tf_feature_residual_v1 as feature
from gx1.audit import native_m5_h1_m5_later_dev_v1 as later
from gx1.audit import native_m5_provider_d1_metrics_v1 as weighted
from gx1.audit.native_m5_h4_transfer_review_v1 import H4, H4_NS, TICK_NS
from gx1.models.native_frozen_logit_calibration_v1 import FIT_CONFIG

host, links, review = feature.host, feature.links, feature.review
model = review.model
FOLD = model.FROZEN_FOLD
LEVEL, AFFINE, RAW = "intercept_only", "intercept_and_nonnegative_slope", "raw_features"
REFERENCES = review.REFERENCES
PROPER = ("NLL", "Brier")
RANK = ("positive_AUC", "positive_AP", "negative_AP")
SOURCE = "gx1/audit/native_m5_h4_probability_calibration_v1.py"
SOURCES = tuple(dict.fromkeys((
    SOURCE, *archive.SOURCES, "gx1/audit/native_m5_provider_d1_metrics_v1.py",
    "gx1/models/native_frozen_logit_calibration_v1.py",
)))
LATER_TERMINAL = {
    "path": str(later.FEATURE_ROOT / "TERMINAL.json"),
    "sha256": "4fbdaf4d9007d18d208a58d130773390ba11130a3d0e156371d27f9660b30896",
}
ROOT_TOL = FIT_CONFIG["side_root_tolerance"]
GRAD_TOL = FIT_CONFIG["activity_gradient_tolerance"]
MAX_ITER = FIT_CONFIG["max_iterations"]


def need(ok, code):
    if not ok:
        raise ValueError("H4_PROBABILITY_CALIBRATION_" + code)


def _digest(value):
    return hashlib.sha256(host.encoded(value)).hexdigest()


def contract():
    return {
        "schema_version": "gx1_h4_frozen_probability_calibration_v1",
        "target": "H4 native +240 min OPP conditioned on known active side",
        "base_vintage": FOLD,
        "fit_axis": "2025 archived chronological score rows; strict common 1440-minute maturity before 2026",
        "later_axis": list(model.LATER_MONTHS),
        "objective": "Unpenalized issue-mean Bernoulli log loss; intercept always free",
        "maps": {LEVEL: "z + b", AFFINE: "a * (z - fit_mean) / fit_std + b, a >= 0"},
        "numerics": "F64 analytic intercept root, profiled nonnegative-slope root and projected gradient witness",
        "root_tolerance": ROOT_TOL,
        "projected_gradient_tolerance": GRAD_TOL,
        "max_iterations": MAX_ITER,
        "primary_references": list(REFERENCES),
        "decision": "For each preregistered map, all five issue-weighted side gains pooled over all three references and both proper gains in >=3 of the same five months against each. Read raw and nested contrasts separately. No selection.",
        "test_data_used": False,
    }


def bindings():
    """Only immutable manifest references, suitable for the run plan."""
    p = host.read(archive.PARENT_PLAN)
    return {
        "later_plan": archive.PARENT_PLAN, "later_terminal": LATER_TERMINAL,
        "later_result": archive.PARENT_RESULT, "later_archives": archive.PARENT_ARCHIVES,
        "warm_plan": p["warm_fit_plan"], "warm_terminal": later.WARM_TERMINAL,
        "warm_result": later.WARM_RESULT, "warm_archives": later.WARM_ARCHIVES,
        "state_result": p["prior_result"], "state_later_result": p["state_later_result"],
        "train_inputs": p["feature_inputs"], "later_inputs": p["inputs"],
        "payloads": {
            "TRAIN_target": p["feature_inputs"]["direction_path_target_arrays"],
            "features": p["feature_inputs"]["feature_archive"], "DEV_tape": p["inputs"]["raw_tape"],
        },
    }


def prepare(bound):
    """Verify exact frozen metadata and archives; open no TRAIN or DEV payload."""
    need(bound == bindings(), "EXACT_PREDECLARED_BINDINGS")
    p, wp = (host.read(bound[f"{key}_plan"]) for key in ("later", "warm"))
    archived, warm, state, later_state = (
        host.read(bound[key]) for key in ("later_result", "warm_result", "state_result", "state_later_result")
    )
    for key, report in (("later", archived), ("warm", warm)):
        t = host.read(bound[f"{key}_terminal"])
        need(t["status"] == "COMPLETE" and t["exit_code"] == 0
             and t["result"] == bound[f"{key}_result"] and t["plan"] == report["plan"] == bound[f"{key}_plan"]
             and t["claim"] == report["claim"] and t["test_data_used"] is report["test_data_used"] is False
             and report["source_unchanged"] is True, "PARENT_TERMINAL_" + key)
    for label in ("SOURCE", "FINAL"):
        feature.archive_verified(bound["warm_archives"][label], bound["warm_plan"], label)
        later.archive_ok(label, bound["later_plan"], bound["later_archives"][label], feature=True)
    fit_score = warm["scores"]["folds"][FOLD]["scores"]
    frozen = archived["frozen_feature_fit"]
    need(wp["target_inputs"] == p["feature_inputs"] == bound["train_inputs"] == links.data.input_refs()
         and p["inputs"] == bound["later_inputs"] == later.later_inputs()
         and p["context_result"] == bound["warm_result"] and p["context_terminal"] == bound["warm_terminal"]
         and p["prior_result"] == wp["frozen_state_result"] == bound["state_result"]
         and p["warm_archives"] == bound["warm_archives"]
         and p["predeclared_axes"] == archived["data_coverage"] == later_state["data_coverage"]
         and p["score_start_utc"] == later.START and p["score_end_exclusive_utc"] == later.END
         and p["frozen_fit_fold"] == frozen["fit_fold"] == FOLD
         and frozen["fit_end_exclusive_ns"] == fit_score["fit_end_exclusive_ns"]
         and fit_score["score_end_exclusive_ns"] == later.LOWER_NS - links.PURGE_NS
         and archived["fit_calls"] == archived["model_forwards"] == 0
         and state["test_data_used"] is later_state["test_data_used"] is False,
         "EXACT_SAME_VINTAGE_AND_PRETEST_RECIPE")
    train, _ = links.data.validate_input_metadata(bound["train_inputs"])
    dev = later.validate_later_inputs(bound["later_inputs"])
    _, _, layout = feature.features.validate_feature_metadata(bound["train_inputs"])
    starts = feature._parent_coefficients(warm, layout)
    normal = warm["scores"]["folds"][FOLD]["fit_normalization"]
    need(feature.optimizer.coefficient_sha256(starts[FOLD])
         == p["frozen_coefficient_sha256"] == frozen["coefficients_sha256"]
         and _digest(normal) == p["frozen_normalization_sha256"] == frozen["fit_normalization_sha256"],
         "EXACT_COEFFICIENT_AND_NORMALIZER_IDENTITY")
    tables = model.frozen_later_tables(state)
    return {"bindings": bound, "train": train, "dev": dev, "archived": archived, "warm": warm,
            "state": state, "later_state": later_state, "starts": starts, "tables": tables}


def _series(issue, y, z):
    need(isinstance(issue, np.ndarray) and issue.dtype == np.int64 and issue.ndim == 1
         and len(issue) > 0 and np.all(np.diff(issue) > 0) and np.all(issue % TICK_NS == 0)
         and isinstance(y, np.ndarray) and y.dtype == np.bool_ and y.shape == issue.shape
         and isinstance(z, np.ndarray) and z.dtype == np.float64 and z.shape == issue.shape
         and np.isfinite(z).all(), "FINITE_KNOWN_H4_SERIES")


def _residual(z, y):
    return np.where(y, -expit(-z), expit(z))


def _loss(z, y):
    return float(np.logaddexp(0.0, np.where(y, -z, z)).mean())


def _intercept(design, y, prior_logit):
    # The smallest (largest) adjusted logit brackets the mean probability root.
    lo = prior_logit - float(design.max()) - 1.0
    hi = prior_logit - float(design.min()) + 1.0
    return float(brentq(lambda b: _residual(design + b, y).mean(), lo, hi,
                        xtol=ROOT_TOL, maxiter=MAX_ITER))


def _fit(issue, y, z):
    _series(issue, y, z)
    start, stop = links._axis(int(FOLD))
    need(issue[0] >= start and issue[-1] < stop - links.PURGE_NS
         and stop == later.LOWER_NS and y.any() and (~y).any(), "MATURE_OUT_OF_SAMPLE_2025_ROWS")
    prior_logit = float(logit(y.mean()))
    center, scale = float(z.mean()), float(z.std())
    need(np.isfinite(scale) and scale > 0.0, "IDENTIFIABLE_TRAIN_LOGIT_SCALE")
    x = (z - center) / scale
    shift = _intercept(z, y, prior_logit)

    def gradient(slope):
        line = slope * x
        b = _intercept(line, y, prior_logit)
        return float(np.mean(x * _residual(line + b, y)))

    slope = 0.0
    if gradient(0.0) < 0.0:
        need(x[~y].max() > x[y].min(), "FINITE_AFFINE_ARGMIN_WITH_OPPOSITE_SIDE_OVERLAP")
        hi = 1.0
        for _ in range(MAX_ITER):
            if gradient(hi) >= 0.0:
                break
            hi *= 2.0
        else:
            raise ValueError("H4_PROBABILITY_CALIBRATION_SLOPE_ROOT_NOT_BRACKETED")
        slope = float(brentq(gradient, 0.0, hi, xtol=ROOT_TOL, maxiter=MAX_ITER))
    b = _intercept(slope * x, y, prior_logit)
    level_z, affine_z = z + shift, slope * x + b
    level_grad = abs(float(_residual(level_z, y).mean()))
    affine_residual = _residual(affine_z, y)
    affine_slope_grad = float(np.mean(x * affine_residual))
    affine_grad = max(abs(float(affine_residual.mean())),
                      abs(affine_slope_grad) if slope > 0.0 else max(0.0, -affine_slope_grad))
    losses = {key: _loss(logit_values, y) for key, logit_values in
              ((RAW, z), (LEVEL, level_z), (AFFINE, affine_z))}
    need(level_grad <= GRAD_TOL and affine_grad <= GRAD_TOL
         and losses[AFFINE] <= losses[LEVEL] + GRAD_TOL and losses[LEVEL] <= losses[RAW] + GRAD_TOL,
         "FINITE_NESTED_CONVEX_ARGMINS")
    return {
        "contract_sha256": _digest(contract()), "converged": True, "fit_end_exclusive_ns": stop,
        "first_issue_ns": int(issue[0]), "last_issue_ns": int(issue[-1]),
        "last_common_target_maturity_ns": int(issue[-1]) + links.PURGE_NS,
        "known_side_rows": len(y), "known_UP_rows": int(y.sum()),
        "issue_ns_sha256": links.data._digest(issue), "side_truth_sha256": links.data._digest(y),
        "raw_logit_sha256": links.data._digest(z), "fit_NLL": losses,
        LEVEL: {"intercept": shift, "projected_gradient_inf_norm": level_grad},
        AFFINE: {"center": center, "scale": scale, "slope_on_standardized_logit": slope, "intercept": b,
                 "slope_on_raw_logit": slope / scale, "projected_gradient_inf_norm": affine_grad,
                 "ranking_flat_at_boundary": slope == 0.0},
    }


def calibrate(prepared):
    """Replay the 2025 fold exactly, then fit on its known H4 side outcomes only."""
    refs = prepared["bindings"]["train_inputs"]
    a = links.load_five_tf_data(refs, prepared["train"])
    X, geometry = feature.features.load_features(refs, a["issue_ns"], a["source_rows"])
    warm, state = prepared["warm"], prepared["state"]
    need(geometry == warm["geometry"], "EXACT_ARCHIVED_TRAIN_FEATURE_GEOMETRY")
    fold = review.bound_fold(a, state, FOLD)
    resid = feature.frozen_fold_feature_residual(X, fold["score"], warm, prepared["starts"], FOLD)
    del X
    replay = review._score_feature_bound(a, fold, FOLD, resid)
    need(replay == warm["scores"]["folds"][FOLD]["scores"], "EXACT_ARCHIVED_2025_FIVE_TF_SCORE_REPLAY")
    known = fold["score_known"][:, H4]
    fit = _fit(a["issue_ns"][fold["score"]][known], fold["score_y"][known, H4],
               (fold["score_offset"][:, H4] + resid[:, H4])[known])
    fit.update(archived_five_tf_score_replayed=True, bindings_sha256=_digest(prepared["bindings"]),
               base_vintage=prepared["archived"]["frozen_feature_fit"], calibration_fit_calls=2)
    return {**fit, "sha256": _digest(fit)}


def _adjust(z, fitted):
    affine = fitted[AFFINE]
    return {LEVEL: z + fitted[LEVEL]["intercept"],
            AFFINE: affine["slope_on_standardized_logit"] * ((z - affine["center"]) / affine["scale"])
            + affine["intercept"]}


def _period(issue, up, logits):
    _series(issue, up, logits[RAW])
    order = np.argsort(logits[RAW], kind="stable")
    distinct = np.diff(logits[RAW][order]) > 0
    new_ties = {}
    for key in (LEVEL, AFFINE):
        differences = np.diff(logits[key][order])
        need(np.all(differences >= 0.0), "MONOTONE_HEAD_PROBABILITY_" + key)
        new_ties[key] = int(np.count_nonzero(distinct & (differences == 0.0)))
    all_known = np.ones(len(up), dtype=bool)
    block = issue // H4_NS
    week = (issue - 4 * model.clock.DAY_NS) // (7 * model.clock.DAY_NS)
    run = np.cumsum(np.r_[True, (np.diff(issue) != TICK_NS) | (up[1:] != up[:-1])])
    arms = {key: model.metrics._binary(z, up) for key, z in logits.items()}
    weightings = {"issue": arms}
    for name, grouping in (("equal_UTC_4h_block", block), ("equal_UTC_week", week),
                           ("equal_contiguous_known_side_run", run)):
        weights = weighted.bar_weights(grouping, all_known)
        weightings[name] = {key: weighted._binary(z, up, weights, all_known) for key, z in logits.items()}
    compared_to = {RAW: REFERENCES, LEVEL: (*REFERENCES, RAW), AFFINE: (*REFERENCES, RAW, LEVEL)}
    result = {}
    for name, values in weightings.items():
        for key, ties in new_ties.items():
            if not ties:
                need(all(values[key][metric] == values[RAW][metric] for metric in RANK),
                     "EXACT_RANKING_UNDER_MONOTONE_MAP_" + key)
        comparisons = {key: {ref: model._gains(values[key], values[ref], model.SIDE_METRICS)
                             for ref in references} for key, references in compared_to.items()}
        result[name] = {"arms": values, "gains": comparisons}
    return {"known_issue_rows": len(up), "UP": int(up.sum()), "DOWN": int((~up).sum()),
            "distinct_adjacent_raw_scores_collapsed": new_ties, "weightings": result}


def _decisions(pooled, months):
    output = {}
    for arm in (LEVEL, AFFINE):
        gains = pooled["weightings"]["issue"]["gains"][arm]
        rank_and_proper = {ref: all(gains[ref][k] is not None and gains[ref][k] > 0.0
                                   for k in model.SIDE_METRICS) for ref in REFERENCES}
        wins = {ref: [month for month, report in months.items()
                      if all((g := report["weightings"]["issue"]["gains"][arm][ref][k]) is not None
                             and g > 0.0 for k in PROPER)] for ref in (*REFERENCES, RAW)}
        output[arm] = {"pooled_all_five_side_scores_strict": rank_and_proper,
                       "proper_gain_months": wins,
                       "complete_gate": all(rank_and_proper.values()) and all(len(wins[r]) >= 3 for r in REFERENCES),
                       "proper_gain_pooled_vs_raw": all(gains[RAW][k] > 0.0 for k in PROPER),
                       "proper_gain_majority_months_vs_raw": len(wins[RAW]) >= 3}
    return output


def evaluate(prepared, fitted):
    """Verify the fit seal before opening DEV and score both maps on identical rows."""
    need(fitted["sha256"] == _digest({k: v for k, v in fitted.items() if k != "sha256"})
         and fitted["contract_sha256"] == _digest(contract()) and fitted["converged"] is True
         and fitted["bindings_sha256"] == _digest(prepared["bindings"])
         and fitted["base_vintage"] == prepared["archived"]["frozen_feature_fit"]
         and fitted["last_common_target_maturity_ns"] < fitted["fit_end_exclusive_ns"] == later.LOWER_NS,
         "FIT_FROZEN_BEFORE_ANY_LATER_PAYLOAD")
    a, coverage = later.load_later_labels(prepared["bindings"]["later_inputs"], prepared["dev"], all_timeframes=True)
    X, geometry = feature.features.load_features(
        prepared["bindings"]["train_inputs"], a["issue_ns"], a["source_rows"], later=True)
    residual, vintage = feature.frozen_later_residual(X, geometry, prepared["warm"])
    del X
    archived, state, old = (prepared[k] for k in ("archived", "state", "later_state"))
    need(coverage == archived["data_coverage"] and geometry == archived["feature_geometry"]
         and vintage == fitted["base_vintage"]
         and review.score_frozen_feature_later(a, state, old["scores"], residual) == archived["scores"],
         "EXACT_ARCHIVED_LATER_FIVE_TF_SCORE_REPLAY")
    rows = np.flatnonzero(a["score_mature"])
    masks = model.metrics._masks({k: a[k][:, H4] for k in model.metrics._LABELS}, rows)
    state_codes = np.column_stack([model.metrics._current_state({
        key: a[key][rows, i] for key in model.metrics._LABELS if key.startswith("current_")
    }) for i in range(len(model.TIMEFRAMES))])
    idx = np.ravel_multi_index(state_codes.T, model.CODE_SHAPE)
    table = prepared["tables"]["H4"]
    newton = table["side_by_code"][idx]
    raw = newton + residual[rows, H4]
    probabilities = {RAW: raw, "newton": newton, "persistence": table["side_persistence"][state_codes[:, H4]],
                     "prior": np.full(len(rows), table["side_prior"]), **_adjust(raw, fitted)}
    known, up = masks[2:]
    issue, y = a["issue_ns"][rows][known], up[known]
    known_logits = {key: value[known] for key, value in probabilities.items()}
    pooled = _period(issue, y, known_logits)
    month_axis = issue.astype("datetime64[ns]").astype("datetime64[M]")
    months = {}
    existing = archived["scores"]["targets"]["H4"]
    all_months = a["issue_ns"][rows].astype("datetime64[ns]").astype("datetime64[M]")
    for month in model.LATER_MONTHS:
        dt = np.datetime64(month, "M")
        take = month_axis == dt
        months[month] = _period(issue[take], y[take], {key: value[take] for key, value in known_logits.items()})
        support = model.metrics._support(masks, all_months == dt)
        need(support == existing["monthly"][month]["support"], "UNCHANGED_H4_MONTHLY_SUPPORT")
        months[month]["support"] = support
    support = model.metrics._support(masks, slice(None))
    need(sum(m["known_issue_rows"] for m in months.values()) == len(y) and support == existing["pooled"]["support"],
         "UNCHANGED_H4_SUPPORT")
    activity = table["activity_persistence"][state_codes[:, H4]]
    joint = {}
    for arm in (LEVEL, AFFINE):
        changed = model._summarize(activity, probabilities[arm], masks)
        uncalibrated = existing["pooled"]["arms"]["candidate"]
        need(changed["activity"] == uncalibrated["activity"]
             and changed["joint"]["one_vs_rest"]["QUIET"] == uncalibrated["joint"]["one_vs_rest"]["QUIET"],
             "EXACT_ACTIVITY_AND_QUIET_MARGINAL")
        joint[arm] = changed["joint"]
    return {"fit_sha256": fitted["sha256"], "exact_later_five_tf_scores_replayed": True,
            "support": support, "pooled": pooled, "monthly": months, "decision": _decisions(pooled, months),
            "joint_issue_weighted": joint, "unchanged_forecast_heads": [tf for tf in model.TIMEFRAMES if tf != "H4"],
            "later_fit_calls": 0, "test_data_used": False}


def qualify_synthetic():
    """Check positive slope, flat boundary and strict maturity without source payload."""
    start, stop = links._axis(int(FOLD))
    z = np.array([-2.0, -1.0, -0.7, -0.3, 0.1, 0.5, 1.2, 2.0])
    y = np.array([False, False, True, False, True, False, True, True])
    issue = start + TICK_NS * np.arange(len(z))
    good = _fit(issue, y, z)
    flat = _fit(issue, ~y, z)
    need(good[AFFINE]["slope_on_raw_logit"] > 0.0 and flat[AFFINE]["ranking_flat_at_boundary"],
         "SYNTHETIC_POSITIVE_AND_FLAT")
    scored = _period(issue, y, {RAW: z, **dict.fromkeys(REFERENCES, z), **_adjust(z, good)})
    need(not any(scored["distinct_adjacent_raw_scores_collapsed"].values()), "SYNTHETIC_RANK_PRESERVED")
    try:
        _fit(stop - links.PURGE_NS - TICK_NS * (len(z) - 1) + TICK_NS * np.arange(len(z)), y, z)
    except ValueError as exc:
        need("MATURE_OUT_OF_SAMPLE_2025_ROWS" in str(exc), "SYNTHETIC_EXACT_ERROR")
    else:
        raise ValueError("H4_PROBABILITY_CALIBRATION_SYNTHETIC_MATURITY_DID_NOT_FAIL_CLOSED")
    try:
        evaluate({}, {**good, "sha256": _digest(good), "interpolated_after_seal": True})
    except ValueError as exc:
        need("FIT_FROZEN_BEFORE_ANY_LATER_PAYLOAD" in str(exc), "SYNTHETIC_FIT_SEAL_EXACT_ERROR")
    else:
        raise ValueError("H4_PROBABILITY_CALIBRATION_SYNTHETIC_SEAL_DID_NOT_FAIL_CLOSED")
    return {"positive_slope": True, "flat_boundary": True, "exact_rank": True,
            "maturity_fail_closed": True, "fit_seal_before_DEV": True}
