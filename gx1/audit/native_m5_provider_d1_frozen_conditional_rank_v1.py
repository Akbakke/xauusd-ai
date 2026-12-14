"""Conditional rank replay of the converged provider D1 side contrast."""

import numpy as np

from gx1.audit import native_m5_d1_provider_side_contrast_run_v1 as contrast
from gx1.audit import native_m5_frozen_conditional_rank_v1 as rank


host, truth, provider, metrics = contrast.host, contrast.truth, contrast.provider, contrast.metrics
SOURCES = tuple(dict.fromkeys((
    "gx1/audit/native_m5_provider_d1_frozen_conditional_rank_v1.py",
    "gx1/audit/native_m5_frozen_conditional_rank_v1.py",
    "gx1/audit/native_m5_d1_provider_side_contrast_run_v1.py",
    "gx1/audit/native_m5_d1_provider_side_score_v1.py",
    "gx1/audit/native_m5_d1_frozen_label_swap_run_v1.py",
    "gx1/audit/native_m5_frozen_sequence_block_effect_run_v1.py",
    "gx1/audit/native_m5_frozen_sequence_readout_run_v1.py",
    "gx1/audit/native_m5_provider_d1_side_review_v1.py",
    *provider.SOURCES, *contrast.solver.SOURCES, *contrast.swap.readout.SOURCES,
)))
PARENT_REFS = {
    "plan": {"path": str(contrast.PLAN),
             "sha256": "b4ec28e3cc2d0f23e90492d5022d86923e83fa643f7c519b5a71f8085e0ca758"},
    "terminal": {"path": str(contrast.ROOT / "TERMINAL.json"),
                 "sha256": "e2c2341a3d8b9b8cb5ee7404beb66c365ca2d26e2350a31f45122371e48e2530"},
    "result": {"path": str(contrast.ROOT / "RESULT.json"),
               "sha256": "52101c981b30f44fc4ecd260b0e82c82a7a5466087d350a760fd7b528143c9a2"},
    "frozen_fit": {"path": str(contrast.ROOT / "FROZEN_FITS.json"),
                   "sha256": "f578d2b3bdb8cb59a191fddeab3d9dc3b50233f29daf16a1605a65a1bd9d5225"},
    "SOURCE": {"path": str(contrast.shared.archive_paths("SOURCE", name=contrast.NAME)[2]),
               "sha256": "c499c61cb1b862e0c4644eed2ff72746b0f3bd9856ec5c8b750ec5494322279f"},
    "FINAL": {"path": str(contrast.shared.archive_paths("FINAL", name=contrast.NAME)[2]),
              "sha256": "c347d85c19719ba0a08aee88ebcb473418b554e39e7c7c053acf4cfbc1777f3c"},
}


def need(ok, code):
    if not ok:
        raise ValueError("PROVIDER_D1_FROZEN_CONDITIONAL_RANK_" + code)


def prepare_provider():
    """Authenticate completed contrast, frozen parameters and provider metadata only."""
    plan, terminal, original, fit = (host.read(PARENT_REFS[k]) for k in ("plan", "terminal", "result", "frozen_fit"))
    inputs = plan["inputs"]
    need(terminal["status"] == "COMPLETE" and terminal["exit_code"] == 0
         and terminal["plan"] == original["plan"] == PARENT_REFS["plan"]
         and terminal["claim"] == original["claim"] and terminal["result"] == PARENT_REFS["result"]
         and original["frozen_fit"] == PARENT_REFS["frozen_fit"]
         and terminal["test_data_used"] is original["test_data_used"] is plan["TEST_authorized"] is False
         and terminal["source_unchanged"] is True
         and original["later_fit_calls"] == original["activity_fit_calls"] == original["native_forwards"] == 0
         and fit["fit_calls"] == original["fit_calls"] == plan["maximum_fits"] == 6
         and fit["historical"] == original["historical"]
         and set(original["later"]["monthly"]) == set(metrics.MONTHS)
         and plan["later_fit_fold"] == "2025"
         and inputs == contrast.bindings(), "EXACT_CONSUMED_D1_CONTRAST")
    contrast.validate_frozen(fit, inputs)
    old = inputs["fixed_activity"]
    for phase in ("SOURCE", "FINAL"):
        contrast.shared.archive_verified(PARENT_REFS[phase], PARENT_REFS["plan"], phase, name=contrast.NAME)
        contrast.shared.archive_verified(old[phase], old["plan"], phase, name=provider.NAME)
    activity = host.read(old["result"])
    need(contrast.paired._digest(activity["fits"]["2025"]) == activity["frozen_2025_fold_sha256"],
         "EXACT_ARCHIVED_ACTIVITY_VINTAGE")
    coverage = host.read(inputs["coverage"]["result"])["scores"]["paired_D1_truth"]
    provider_refs = inputs["provider_inputs"]
    meta = {role: truth.validate_provider_d1_inputs(refs, role) for role, refs in provider_refs.items()}
    return {"inputs": inputs, "provider_inputs": provider_refs, "provider_meta": meta,
            "coverage": coverage, "parent_result": original, "fit": fit, "activity": activity}


def _rank_period(window, forecasts, own, activity, expected):
    original = contrast.scoring.score_side(window, **forecasts, activity_logit=activity)
    need(host.encoded(original) == host.encoded(expected), "EXACT_ARCHIVED_D1_SCORES")

    common = window["side_known"]
    y = window["side_up"][common]
    codes = own[window["rows"][common]].astype(np.int64, copy=False)
    arms = {"candidate": forecasts["native"][common], "reference": forecasts["persistence"][common]}
    starts = window["target_start_ns"]
    weights = {"issue_weighted": np.ones(len(y), dtype=np.float64),
               "equal_provider_bar": metrics.bar_weights(starts, common)[common]}
    result = {"support": original["support"], "immutable_probability_scores_reproduced": True}
    for key, w in weights.items():
        measured = rank.decompose_rank(arms, y, codes, w)
        for arm, archive_name in (("candidate", "native"), ("reference", "persistence")):
            actual = measured["arms"][arm]["full"]["auc"]
            baseline = original[key]["arms"][archive_name]["positive_AUC"]
            need((actual is baseline is None) or
                 (actual is not None and baseline is not None and
                  np.isclose(actual, baseline, rtol=1e-12, atol=1e-12)), "EXACT_AUC_REFERENCE")
        within = measured["arms"]["reference"]["within"]
        need(within["strict_win_mass"] == 0 and np.isclose(within["tie_mass"], within["pair_mass"],
                                                            rtol=1e-12, atol=1e-12),
             "OWN_STATE_PERSISTENCE_TIES")
        result[key] = measured
    return result


def _period(context, window, X, own, vintage, forecasts, activity_score, expected):
    activity = contrast.frozen_activity(X, own, window, context["activity"]["fits"][vintage], activity_score)
    return _rank_period(window, forecasts, own, activity, expected)


def replay_provider(context, arrays, X, ordered, positions, role):
    """Reuse shared feature and latent arrays; read only the declared provider target archive."""
    need(role in ("TRAIN", "DEV"), "EXACT_PROVIDER_ROLE")
    aligned = contrast.swap.provider_data(context["inputs"], role, arrays, context["provider_meta"],
                                           context["coverage"])
    own = provider._current_d1(arrays)
    by_period = context["coverage"][role]["by_score_period"]
    original, activity = context["parent_result"], context["activity"]
    if role == "TRAIN":
        historical = {}
        for year, bounds in truth.provider_score_windows(role).items():
            window = truth.provider_fold_slice(arrays["issue_ns"], aligned, *bounds)
            provider._coverage_guard(window, by_period[year])
            forecasts = contrast.logits(X, ordered, positions, own, window, context["fit"]["fits"][year])
            historical[year] = _period(context, window, X, own, year, forecasts,
                                       activity["historical"][year], original["historical"][year])
        return historical

    windows, pooled = provider.later_windows(arrays, aligned, by_period)
    forecasts = contrast.logits(X, ordered, positions, own, pooled, context["fit"]["fits"]["2025"])
    report = {"pooled": _period(context, pooled, X, own, "2025", forecasts,
                                activity["later"]["pooled"], original["later"]["pooled"]),
              "monthly": {}}
    for month, window in windows.items():
        rows = np.searchsorted(pooled["rows"], window["rows"])
        need(np.array_equal(pooled["rows"][rows], window["rows"]), "EXACT_MONTHLY_SCORE_ROWS")
        sliced = {key: values[rows] for key, values in forecasts.items()}
        report["monthly"][month] = _period(context, window, X, own, "2025", sliced,
                                           activity["later"]["monthly"][month], original["later"]["monthly"][month])
    return report
