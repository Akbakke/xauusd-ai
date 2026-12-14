"""Matched, frozen-base comparison of one ordered and one interleaved historical contrast."""

import hashlib
from types import SimpleNamespace

import numpy as np

from gx1.audit import native_m5_h4_probability_calibration_v1 as base

feature, host, links, review = base.feature, base.host, base.links, base.review
model, optimizer, projection = review.model, feature.optimizer, feature.features
ARMS = ("ordered", "interleaved")
WARM = "warm_features"
REFERENCES = (*review.REFERENCES, WARM)
YEARS = tuple(str(year) for year in links.baseline.YEARS)
FROZEN_FOLD = model.FROZEN_FOLD
WIDTH = 1569
SOURCES = tuple(dict.fromkeys(("gx1/audit/native_m5_five_tf_history_order_v1.py", *base.SOURCES)))


def require(ok, detail):
    if not ok:
        raise ValueError("FIVE_TF_HISTORY_ORDER_" + detail)


def _digest(doc):
    return hashlib.sha256(host.encoded(doc)).hexdigest()


def contract():
    return {
        "target": "Existing five rolling, known active-side forecasts at +5, +15, +60, +240 and +1440 minutes.",
        "base": "Exact original 2947-column, fold-vintage warm forecast with no new fit of base parameters.",
        "contrast_arms": {
            "ordered": "Mean of the more recent group minus mean of the older group among W-1 prior closed bars.",
            "interleaved": "Fixed alternating groups among the identical W-1 bars and with the same group sizes.",
        },
        "contrast_width_per_arm": WIDTH,
        "normalization": "Identical fit-prefix-only StandardScaler rule for each arm, applied to contrast columns only.",
        "optimizer": optimizer.solver_contract(),
        "fit_folds": list(YEARS),
        "later_vintage": FROZEN_FOLD,
        "later_months": list(model.LATER_MONTHS),
        "historical_gate": "Both arms converge on the matched prefix. All five side gains strictly positive in every fold versus interleaved, warm, Newton, persistence and prior.",
        "later_gate": "Use only authenticated 2025 maps; all five pooled side gains strictly positive and both proper gains in at least three months against every comparator.",
        "activity_and_quiet": "Hold original activity logits and QUIET marginal fixed. UNKNOWN support and all outcome masks unchanged.",
        "selection_on_score": False,
        "TEST_authorized": False,
    }


def _projection_contract(refs):
    _, _, layout = projection.validate_feature_metadata(refs)
    return projection.history_contrast_contract(layout)


def bindings():
    refs = base.bindings()
    return {**refs, "history_projection": _projection_contract(refs["train_inputs"])}


def prepare(bound):
    refs = {key: value for key, value in bound.items() if key != "history_projection"}
    prepared = base.prepare(refs)
    require(bound["history_projection"] == _projection_contract(refs["train_inputs"]),
            "EXACT_PREDECLARED_HISTORY_PARTITIONS")
    return {**prepared, "bindings": bound}


def _same_arm_axes(matrix, geometry, contrasts, contrast_geometry, expected):
    require(tuple(contrasts) == ARMS and all(
        isinstance(x, np.ndarray) and x.dtype == np.float32 and x.flags.c_contiguous
        and x.shape == (len(matrix), WIDTH) for x in contrasts.values())
        and {k: contrast_geometry[k] for k in expected} == expected
        and contrast_geometry["feature_columns"] == geometry["feature_columns"][geometry["snapshot_width"]:]
        and contrast_geometry["base_feature_matrix_sha256"] == geometry["feature_matrix_sha256"]
        and all(contrast_geometry[key] == geometry[key] for key in (
            "rows", "issue_ns_sha256", "source_rows_sha256", "later_dev", "TEST_rows")),
        "MATCHED_CONTRAST_AXES")


def _fit(x, rows, offset, up, known):
    scaler = feature._scaler(x, rows)
    fit_x = np.empty((len(rows), x.shape[1]), dtype=np.float32)
    for start in range(0, len(rows), feature.MODEL_CHUNK):
        take = slice(start, start + feature.MODEL_CHUNK)
        fit_x[take] = feature._standardize(x, rows[take], scaler)
    coef, witness = optimizer.fit_residual(fit_x, offset, up, known)
    return {"coefficients": coef.tolist(), "fit": witness,
            "prefix": {"rows": len(rows), "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                       "constant_coordinates": int(np.count_nonzero(scaler.var_ == 0))}}


def _correction(x, rows, fitted):
    scaler = SimpleNamespace(
        mean_=np.asarray(fitted["prefix"]["mean"], dtype=np.float64),
        scale_=np.asarray(fitted["prefix"]["scale"], dtype=np.float64))
    coef = np.asarray(fitted["coefficients"], dtype=np.float64)
    shape = (x.shape[1], len(model.TIMEFRAMES))
    require(coef.shape == shape and scaler.mean_.shape == scaler.scale_.shape == shape[:1]
            and np.isfinite(scaler.mean_).all() and np.isfinite(scaler.scale_).all()
            and np.all(scaler.scale_ > 0), "EXACT_PREFIX_TRANSFORM")
    correction = np.empty((len(rows), shape[1]), dtype=np.float64)
    for start in range(0, len(rows), feature.MODEL_CHUNK):
        take = slice(start, start + feature.MODEL_CHUNK)
        standardized = feature._standardize(x, rows[take], scaler)
        correction[take] = optimizer.predict_residual(standardized, np.zeros_like(correction[take]), coef)
    return correction


def _converged(witness, timeframe):
    return (witness["optimizer_success"] is True and witness["optimizer_status"] == 0
            and witness["certificate_status"] == "COMPLETE"
            and witness["heads"][timeframe]["gradient_certificate_passed"] is True
            and witness["heads"][timeframe]["converged"] is True)


def _same_support(candidate, warm):
    return (candidate["activity"] == warm["activity"]
            and (candidate["joint"] is None if warm["joint"] is None else
                 candidate["joint"]["one_vs_rest"]["QUIET"] == warm["joint"]["one_vs_rest"]["QUIET"]))


def _compare(warm_scope, ordered_scope, interleaved_scope):
    matched = {arm: scope for arm, scope in zip(ARMS, (ordered_scope, interleaved_scope))}
    warm = warm_scope["arms"]
    for scope in matched.values():
        require(scope["support"] == warm_scope["support"]
                and all(scope["arms"][key] == warm[key] for key in review.REFERENCES)
                and _same_support(scope["arms"]["candidate"], warm["candidate"]),
                "UNCHANGED_PRIOR_PERSISTENCE_NEWTON_AND_QUIET")
    arms = {**{name: scope["arms"]["candidate"] for name, scope in matched.items()},
            WARM: warm["candidate"], **{name: warm[name] for name in review.REFERENCES}}
    gains = {}
    for arm, peer in (ARMS, ARMS[::-1]):
        score = arms[arm]
        gains[arm] = {
            name: {"side": model._gains(score["side"], arms[name]["side"], model.SIDE_METRICS),
                   "joint": (model._gains(score["joint"], arms[name]["joint"], model.JOINT_METRICS)
                             if score["joint"] is not None else None)}
            for name in (*REFERENCES, peer)}
    return {"support": warm_scope["support"], "arms": arms, "gains": gains}


def _year_comparison(arrays, fold, warm, contrasts, fits, year):
    evaluated = {arm: review._score_feature_bound(arrays, fold, year, warm["base_score"] + contrasts[arm])
                 for arm in ARMS}
    archived = warm["scores"]
    compared = {}
    for tf in model.TIMEFRAMES:
        compared[tf] = _compare(archived["targets"][tf], *(evaluated[a]["targets"][tf] for a in ARMS))
        compared[tf]["converged_by_arm"] = {a: _converged(fits[a]["fit"], tf) for a in ARMS}
    i = model.TIMEFRAMES.index("H4")
    known, up = fold["score_known"][:, i], fold["score_y"][:, i]
    issue = arrays["issue_ns"][fold["score"]][known]
    offset = fold["score_offset"][:, i][known]
    residual = warm["base_score"][:, i][known]
    arms = {arm: offset + (residual + contrasts[arm][:, i][known]) for arm in ARMS}
    compared["H4"]["dependence_sensitivity"] = {
        counter: review._h4_sensitivity(issue, up[known], ref, arms["ordered"])
        for counter, ref in ((WARM, offset + residual), ("interleaved", arms["interleaved"]))}
    scope = {k: archived[k] for k in ("year", "fit_rows", "score_rows", "fit_end_exclusive_ns",
                                     "score_start_ns", "score_end_exclusive_ns")}
    return {**scope, "targets": compared, "exact_warm_and_three_reference_scores_replayed": True}


def fit_history(prepared):
    """Replay warm history, then fit on the same earlier rows; open no DEV input."""
    refs = prepared["bindings"]["train_inputs"]
    a = links.load_five_tf_data(refs, prepared["train"])
    base_x, geometry, contrast, contrast_geometry = projection.load_features_and_history_contrasts(
        refs, a["issue_ns"], a["source_rows"])
    _same_arm_axes(base_x, geometry, contrast, contrast_geometry, prepared["bindings"]["history_projection"])
    warm, state = prepared["warm"], prepared["state"]
    require(geometry == warm["geometry"], "EXACT_FROZEN_TRAIN_FEATURE_GEOMETRY")

    folds, frozen_offsets, reports, fitted = {}, {}, {}, {}
    for year in YEARS:
        fold = review.bound_fold(a, state, year)
        warm_year = warm["scores"]["folds"][year]
        review._require_converged_warm_fold(warm_year, fold)
        history = feature.frozen_fold_feature_residual(base_x, fold["fit"], warm, prepared["starts"], year)
        residual = feature.frozen_fold_feature_residual(base_x, fold["score"], warm, prepared["starts"], year)
        previous = review._score_feature_bound(a, fold, year, residual)
        require(previous == warm_year["scores"], "EXACT_FROZEN_YEAR_SCORE_REPLAY:" + year)
        folds[year] = fold
        frozen_offsets[year] = {"fit_logit": fold["fit_offset"] + history,
                                "base_score": residual, "scores": previous}
    del base_x

    for year, fold in folds.items():
        anchor = frozen_offsets[year]
        fits, corrections = {}, {}
        for arm, values in contrast.items():
            fits[arm] = _fit(values, fold["fit"], anchor["fit_logit"], fold["fit_y"], fold["fit_known"])
            corrections[arm] = _correction(values, fold["score"], fits[arm])
        reports[year] = _year_comparison(a, fold, anchor, corrections, fits, year)
        fitted[year] = fits
    fitted_doc = {
        "fits": fitted, "historical": reports, "train_contrast_geometry": contrast_geometry,
        "bindings_sha256": _digest(prepared["bindings"]), "contract_sha256": _digest(contract()),
        "frozen_base_vintage": prepared["archived"]["frozen_feature_fit"],
        "fit_calls": len(YEARS) * len(ARMS), "test_data_used": False,
    }
    return {**fitted_doc, "sha256": _digest(fitted_doc)}


def _passes(gains, keys):
    return all(gains[key] is not None and gains[key] > 0.0 for key in keys)


def _decision(history, targets):
    by_tf = {}
    for tf, dev in targets.items():
        annual, pooled, months = {}, {}, {}
        fit_ok = all(history[FROZEN_FOLD]["targets"][tf]["converged_by_arm"].values())
        for name in (*REFERENCES, ARMS[1]):
            annual[name] = {}
            for year, report in history.items():
                head = report["targets"][tf]
                annual[name][year] = (all(head["converged_by_arm"].values())
                                      and _passes(head["gains"]["ordered"][name]["side"], model.SIDE_METRICS))
            pooled[name] = _passes(dev["pooled"]["gains"][ARMS[0]][name]["side"], model.SIDE_METRICS)
            months[name] = [month for month, report in dev["monthly"].items()
                            if _passes(report["gains"][ARMS[0]][name]["side"], ("NLL", "Brier"))]
        historical_pass = all(all(folds.values()) for folds in annual.values())
        later_pass = fit_ok and all(pooled.values()) and all(len(won) >= 3 for won in months.values())
        by_tf[tf] = {"historical_all_five_side_metrics_by_reference_and_year": annual,
                     "historical_pass": historical_pass, "later_both_frozen_arm_fits_converged": fit_ok,
                     "later_pooled_all_five_side_metrics_by_reference": pooled,
                     "later_months_with_both_proper_gains_by_reference": months,
                     "later_pass": later_pass, "qualified": historical_pass and later_pass}
    return {"by_timeframe": by_tf,
            "all_five_timeframes_qualified": all(entry["qualified"] for entry in by_tf.values())}


def _later_h4_sensitivity(a, state, warm_residual, corrections):
    idx = model.TIMEFRAMES.index("H4")
    rows = np.flatnonzero(a["score_mature"])
    known, up = model.metrics._masks({key: a[key][:, idx] for key in model.metrics._LABELS}, rows)[2:]
    current = np.column_stack([model.metrics._current_state({
        key: a[key][rows, i] for key in model.metrics._LABELS if key.startswith("current_")
    }) for i in range(len(model.TIMEFRAMES))])
    code = np.ravel_multi_index(current.T, model.CODE_SHAPE)
    offset = model.frozen_later_tables(state)["H4"]["side_by_code"][code][known]
    residual = warm_residual[rows[known], idx]
    issue = a["issue_ns"][rows][known]
    arms = {arm: offset + (residual + corrections[arm][rows[known], idx]) for arm in ARMS}
    return {cmp: review._h4_sensitivity(issue, up[known], values, arms["ordered"])
            for cmp, values in ((WARM, offset + residual), ("interleaved", arms["interleaved"]))}


def score_later(prepared, fitted):
    """Verify the frozen calibration boundary before opening January–May tape."""
    require(fitted["sha256"] == _digest({k: v for k, v in fitted.items() if k != "sha256"})
            and fitted["contract_sha256"] == _digest(contract())
            and fitted["bindings_sha256"] == _digest(prepared["bindings"])
            and fitted["frozen_base_vintage"] == prepared["archived"]["frozen_feature_fit"]
            and fitted["test_data_used"] is False and set(fitted["fits"]) == set(YEARS),
            "FROZEN_FITS_BEFORE_LATER_PAYLOAD")
    refs = prepared["bindings"]
    a, coverage = base.later.load_later_labels(refs["later_inputs"], prepared["dev"], all_timeframes=True)
    base_x, geometry, contrast, contrast_geometry = projection.load_features_and_history_contrasts(
        refs["train_inputs"], a["issue_ns"], a["source_rows"], later=True)
    _same_arm_axes(base_x, geometry, contrast, contrast_geometry, prepared["bindings"]["history_projection"])
    warm, state, old, archived = (prepared[k] for k in ("warm", "state", "later_state", "archived"))
    warm_residual, frozen = feature.frozen_later_residual(base_x, geometry, warm)
    del base_x
    require(coverage == archived["data_coverage"] and geometry == archived["feature_geometry"]
            and frozen == fitted["frozen_base_vintage"], "EXACT_MATCHED_FROZEN_LATER_GEOMETRY")
    warm_scores = review.score_frozen_feature_later(a, state, old["scores"], warm_residual)
    require(warm_scores == archived["scores"], "EXACT_FROZEN_LATER_SCORE_REPLAY")

    row = np.arange(len(a["issue_ns"]), dtype=np.int64)
    corrections = {arm: _correction(values, row, fitted["fits"][FROZEN_FOLD][arm])
                   for arm, values in contrast.items()}
    candidates = {arm: review.score_frozen_feature_later(a, state, old["scores"], warm_residual + corrections[arm])
                  for arm in ARMS}
    targets = {}
    for tf in model.TIMEFRAMES:
        old_tf = warm_scores["targets"][tf]
        newer = [candidates[arm]["targets"][tf] for arm in ARMS]
        targets[tf] = {
            "pooled": _compare(old_tf["pooled"], *(entry["pooled"] for entry in newer)),
            "monthly": {month: _compare(old_tf["monthly"][month], *(entry["monthly"][month] for entry in newer))
                        for month in model.LATER_MONTHS},
        }
    targets["H4"]["dependence_sensitivity"] = _later_h4_sensitivity(a, state, warm_residual, corrections)
    return {
        "fit_sha256": fitted["sha256"], "later_contrast_geometry": contrast_geometry,
        "targets": targets, "decision": _decision(fitted["historical"], targets),
        "exact_archived_warm_and_reference_scores_replayed": True,
        "later_fit_calls": 0, "test_data_used": False,
    }


def qualify_synthetic():
    """Exercise matched fits, strict score gains and a failed frozen receipt."""
    n = 80
    row = np.arange(n, dtype=np.int64)
    x = np.column_stack((np.sin(row), np.cos(row), np.sin(row / 4))).astype(np.float32)
    zeros = np.zeros((n, len(model.TIMEFRAMES)), dtype=np.float64)
    actual = (x[:, [0]] > 0) ^ (np.arange(len(model.TIMEFRAMES)) == 3)
    known = np.broadcast_to(row[:, None] % 7 != 0, zeros.shape)
    changed_unknown = actual ^ ~known
    one = _fit(x, row, zeros, actual, known)
    two = _fit(x, row, zeros, changed_unknown, known)
    left = _correction(x, row, one)
    require(one["coefficients"] == two["coefficients"] and np.array_equal(left, _correction(x, row, two))
            and all(_converged(one["fit"], tf) for tf in model.TIMEFRAMES), "SYNTHETIC_EXACT_UNKNOWN_EXCLUSION")
    require(_passes({"NLL": 0.01, "Brier": 0.01}, ("NLL", "Brier"))
            and not _passes({"NLL": 0.01, "Brier": 0.0}, ("NLL", "Brier"))
            and not _passes({"NLL": None, "Brier": 0.01}, ("NLL", "Brier")), "SYNTHETIC_STRICT_SCORE_GATE")
    try:
        score_later({}, {"sha256": "tampered"})
    except ValueError as error:
        require(str(error).endswith("FROZEN_FITS_BEFORE_LATER_PAYLOAD"), "SYNTHETIC_RECEIPT_EXACT_ERROR")
    else:
        raise ValueError("FIVE_TF_HISTORY_ORDER_SYNTHETIC_FROZEN_RECEIPT_ACCEPTED")
    return {"synthetic_convergence_and_unknown_parity": True, "strict_score_gate": True,
            "reject_tampered_fits_before_later_open": True}
