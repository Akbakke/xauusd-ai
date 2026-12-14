"""Matched CPU residual readouts over two authentic frozen native caches."""

import numpy as np

from gx1.audit import native_m5_five_tf_history_order_v1 as paired
from gx1.audit import native_m5_frozen_sequence_cache_axes_v1 as axes

base = paired.base
feature, review, model = paired.feature, paired.review, paired.model
ARMS = ("ordered", "anchored_reversed")
SOURCE = "gx1/audit/native_m5_frozen_sequence_readout_v1.py"
SOURCES = tuple(dict.fromkeys((SOURCE, *paired.SOURCES, *axes.SOURCES)))
WIDTH = 128
FROZEN_FOLD = paired.FROZEN_FOLD


def need(ok, detail):
    if not ok:
        raise ValueError("FROZEN_NATIVE_SEQUENCE_READOUT_" + detail)


def contract():
    return {
        **paired.contract(),
        "base": "Exact archived prior, persistence, Newton and 2947-column fold-vintage warm forecasts.",
        "contrast_arms": {
            "ordered": "Frozen 2021 donor on original causal native sequences.",
            "anchored_reversed": "Same frozen donor after paired historical reversal, with final anchors fixed.",
        },
        "contrast_width_per_arm": len(model.TIMEFRAMES) * WIDTH,
        "history_prefix_lower_ns": axes.donor.ORIGINAL_CUTOFF,
        "history_prefix_rule": "Readout fit only on the original mature fit axis at or after donor cutoff. Scored issues and outcome masks stay untouched.",
        "normalization": "Existing shared scaler, fit separately per arm on the same post-donor chronological prefix.",
        "historical_gate": "Both arms converge for all timeframes. Ordered improves all five side metrics against every comparator in each fold.",
    }


def _matched_arrays(cached_axes, cubes, labels, positions):
    issue, source_rows = labels["issue_ns"], labels["source_rows"]
    need(set(cached_axes) == {"issue_ns", "source_rows"} and set(cubes) == set(ARMS)
         and all(isinstance(cached_axes[k], np.ndarray) and cached_axes[k].dtype == np.int64
                 and cached_axes[k].ndim == 1 and np.array_equal(cached_axes[k], a[positions])
                 for k, a in (("issue_ns", issue), ("source_rows", source_rows))),
         "EXACT_CACHE_AXIS_AND_LABEL_ROWS")
    shape = (len(positions), len(model.TIMEFRAMES), WIDTH)
    for arm, a in cubes.items():
        need(isinstance(a, np.ndarray) and a.dtype == np.dtype("<f4") and a.flags.c_contiguous
             and a.shape == shape, "EXACT_C_F32_CUBE:" + arm)
        for i in range(0, len(a), feature.MODEL_CHUNK):
            need(np.isfinite(a[i:i + feature.MODEL_CHUNK]).all(), "FINITE_LATENTS:" + arm)
    return {alias: cubes[arm].reshape(len(positions), -1) for alias, arm in zip(paired.ARMS, ARMS)}


def _rename(value, before, after):
    """Use the existing scorer's internal peer name without publishing that name."""
    if isinstance(value, dict):
        return {after if k == before else k: _rename(v, before, after) for k, v in value.items()}
    if isinstance(value, list):
        return [_rename(v, before, after) for v in value]
    return after if isinstance(value, str) and value == before else value


def _physical_coverage(warm_matrix, geometry, labels):
    return (isinstance(warm_matrix, np.ndarray) and warm_matrix.dtype == np.float32
            and warm_matrix.flags.c_contiguous
            and warm_matrix.shape == (len(labels["issue_ns"]), 2947)
            and geometry["issue_ns_sha256"] == paired.links.data._digest(labels["issue_ns"])
            and geometry["source_rows_sha256"] == paired.links.data._digest(labels["source_rows"]))


def fit_history(prepared, arrays, warm_matrix, warm_geometry, history_axes, history_cubes, cache_ref):
    """Fit only the donor-disjoint prefix, using already authenticated historical inputs."""
    warm, state = prepared["warm"], prepared["state"]
    need(warm_geometry == warm["geometry"] and _physical_coverage(warm_matrix, warm_geometry, arrays),
         "EXACT_WARM_HISTORY_MATRIX")
    issue = arrays["issue_ns"]
    positions = np.flatnonzero(axes._history_union(issue, state["scores"]["folds"]))
    matrices = _matched_arrays(history_axes, history_cubes, arrays, positions)
    anchors, historical, fits = {}, {}, {}
    for year in paired.YEARS:
        fold = review.bound_fold(arrays, state, year)
        original = warm["scores"]["folds"][year]
        review._require_converged_warm_fold(original, fold)
        score = fold["score"]
        retained = issue[fold["fit"]] >= axes.donor.ORIGINAL_CUTOFF
        fit = fold["fit"][retained]
        need(len(fit) > 0 and issue[fit[-1]] < fold["fit_end_exclusive_ns"], "ELIGIBLE_PREFIX:" + year)
        fit_rows, score_rows = np.searchsorted(positions, fit), np.searchsorted(positions, score)
        need(np.array_equal(positions[fit_rows], fit) and np.array_equal(positions[score_rows], score),
             "EXACT_FIT_AND_SCORE_POSITIONS:" + year)
        history = feature.frozen_fold_feature_residual(warm_matrix, fit, warm, prepared["starts"], year)
        residual = feature.frozen_fold_feature_residual(warm_matrix, score, warm, prepared["starts"], year)
        replay = review._score_feature_bound(arrays, fold, year, residual)
        need(replay == original["scores"], "EXACT_FROZEN_YEAR_SCORE_REPLAY:" + year)
        anchors[year] = (fold, retained, fit_rows, score_rows, fold["fit_offset"][retained] + history,
                         {"base_score": residual, "scores": replay})
    del warm_matrix

    for year, (fold, retained, fit_rows, score_rows, offset, anchor) in anchors.items():
        fitted = {}
        for arm, x in matrices.items():
            fitted[arm] = paired._fit(x, fit_rows, offset, fold["fit_y"][retained],
                                      fold["fit_known"][retained])
            need(fitted[arm]["prefix"]["rows"] == len(fit_rows), "EXACT_SCALER_PREFIX:" + year)
        corrections = {arm: paired._correction(x, score_rows, fitted[arm]) for arm, x in matrices.items()}
        report = paired._year_comparison(arrays, fold, anchor, corrections, fitted, year)
        report.update({
            "readout_fit_rows": len(fit_rows),
            "readout_fit_issue_ns_sha256": paired.links.data._digest(history_axes["issue_ns"][fit_rows]),
            "readout_fit_source_rows_sha256": paired.links.data._digest(history_axes["source_rows"][fit_rows]),
        })
        fits[year], historical[year] = fitted, report

    doc = _rename({"historical": historical, "fits": fits}, paired.ARMS[1], ARMS[1])
    doc.update({
        "fit_calls": len(ARMS) * len(paired.YEARS),
        "contract_sha256": paired._digest(contract()),
        "reference_bindings_sha256": paired._digest(prepared["bindings"]),
        "cache_binding_sha256": paired._digest(cache_ref),
        "frozen_base_vintage": prepared["archived"]["frozen_feature_fit"],
        "test_data_used": False,
    })
    return {**doc, "sha256": paired._digest(doc)}


def validate_frozen(prepared, fitted, cache_ref):
    """Call before opening any late payload; verify convergence and immutable binding."""
    need(fitted.get("sha256") == paired._digest({k: v for k, v in fitted.items() if k != "sha256"})
         and fitted.get("contract_sha256") == paired._digest(contract())
         and fitted["reference_bindings_sha256"] == paired._digest(prepared["bindings"])
         and fitted["cache_binding_sha256"] == paired._digest(cache_ref)
         and fitted["frozen_base_vintage"] == prepared["archived"]["frozen_feature_fit"]
         and fitted["test_data_used"] is False and fitted["fit_calls"] == len(ARMS) * len(paired.YEARS)
         and set(fitted["fits"]) == set(fitted["historical"]) == set(paired.YEARS),
         "FROZEN_FITS_BEFORE_LATER_PAYLOAD")
    need(all(set(fitted["fits"][yr]) == set(ARMS)
             and all(paired._converged(fitted["fits"][yr][arm]["fit"], tf)
                     and fitted["historical"][yr]["targets"][tf]["converged_by_arm"][arm] is True
                     for arm in ARMS for tf in model.TIMEFRAMES)
             for yr in paired.YEARS), "ALL_PREFIX_READOUTS_CONVERGED")
    return fitted["sha256"]


def score_later(prepared, arrays, coverage, warm_matrix, warm_geometry,
                later_axes, later_cubes, cache_ref, fitted):
    """Score the frozen 2025 vintage only, conserving every original score mask."""
    frozen_hash = validate_frozen(prepared, fitted, cache_ref)
    warm, state, old, archived = (prepared[k] for k in ("warm", "state", "later_state", "archived"))
    need(warm_geometry == archived["feature_geometry"] and coverage == archived["data_coverage"]
         and _physical_coverage(warm_matrix, warm_geometry, arrays), "EXACT_WARM_LATER_MATRIX")
    mask = arrays["score_mature"]
    need(isinstance(mask, np.ndarray) and mask.dtype == np.bool_ and mask.shape == arrays["issue_ns"].shape,
         "EXACT_LATER_ELIGIBILITY_TYPE")
    positions = np.flatnonzero(mask)
    need(len(positions) == axes.COHORT_ROWS["LATER"], "EXACT_LATER_MATURE_ROW_COUNT")
    matrices = _matched_arrays(later_axes, later_cubes, arrays, positions)
    warm_residual, frozen = feature.frozen_later_residual(warm_matrix, warm_geometry, warm)
    del warm_matrix
    need(frozen == fitted["frozen_base_vintage"], "EXACT_MATCHED_FROZEN_LATER_VINTAGE")
    warm_scores = review.score_frozen_feature_later(arrays, state, old["scores"], warm_residual)
    need(warm_scores == archived["scores"], "EXACT_FROZEN_LATER_SCORE_REPLAY")

    corrections = {}
    for alias, arm in zip(paired.ARMS, ARMS):
        residual = np.zeros_like(warm_residual)
        residual[positions] = paired._correction(matrices[alias], np.arange(len(positions), dtype=np.int64),
                                                 fitted["fits"][FROZEN_FOLD][arm])
        corrections[alias] = residual
    scored = {arm: review.score_frozen_feature_later(arrays, state, old["scores"], warm_residual + residual)
              for arm, residual in corrections.items()}
    targets = {}
    for tf in model.TIMEFRAMES:
        ref = warm_scores["targets"][tf]
        arms = [scored[arm]["targets"][tf] for arm in paired.ARMS]
        targets[tf] = {
            "pooled": paired._compare(ref["pooled"], *(a["pooled"] for a in arms)),
            "monthly": {month: paired._compare(ref["monthly"][month], *(a["monthly"][month] for a in arms))
                        for month in model.LATER_MONTHS},
        }
    targets["H4"]["dependence_sensitivity"] = paired._later_h4_sensitivity(
        arrays, state, warm_residual, corrections)
    history = _rename(fitted["historical"], ARMS[1], paired.ARMS[1])
    out = _rename({"targets": targets, "decision": paired._decision(history, targets)}, paired.ARMS[1], ARMS[1])
    return {**out, "fit_sha256": frozen_hash, "later_fit_calls": 0, "test_data_used": False,
            "exact_archived_warm_and_reference_scores_replayed": True}
