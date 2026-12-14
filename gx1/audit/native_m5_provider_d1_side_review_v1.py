"""Replay the consumed provider D1 forecasts and attribute the known-side error."""

import hashlib
from pathlib import Path
import time

import numpy as np
from scipy.special import expit, xlogy

from gx1.audit import native_m5_provider_d1_probability_v1 as parent


host, metrics, truth = parent.host, parent.metrics, parent.truth
SOURCES = ("gx1/audit/native_m5_provider_d1_side_review_v1.py", *parent.SOURCES)
PARENT_REFS = {
    "plan": {"path": str(parent.PLAN),
             "sha256": "6d3033f6ec40c7e88a48d9db62294a42046a7381da2e60a00f1d9a111a718e3d"},
    "terminal": {"path": str(parent.ROOT / "TERMINAL.json"),
                 "sha256": "06949f51cb523f1e044429420a9009a3e236b5f428d2125a13d0929d40c53f5c"},
    "result": {"path": str(parent.ROOT / "RESULT.json"),
               "sha256": "9df6826d7f9085ce2645cf9ec3d9e9bb47c143db5164cc9bf01fc1f716f4d211"},
    "SOURCE": {"path": str(parent.archive_paths("SOURCE")[2]),
               "sha256": "fadb83e855202ec361181024341f9c1e383b18e4810c6c27db20910a01629df3"},
    "FINAL": {"path": str(parent.archive_paths("FINAL")[2]),
              "sha256": "a2643f5b931a3232c80b0195fc92d4b9d7f9bb15d2e853d8cc0f0bfc60f7df10"},
}


def _require(ok, key):
    if not ok:
        raise ValueError("PROVIDER_D1_SIDE_REVIEW_" + key)


def payload_refs(plan):
    return {
        **{key: plan["target_inputs"][key] for key in ("direction_path_target_arrays", "feature_archive")},
        **{role: refs["arrays"] for role, refs in plan["provider_inputs"].items()},
        "later_tape": plan["later_inputs"]["raw_tape"],
    }


def _check_archives(plan, claim):
    for phase, required in (("SOURCE", [PARENT_REFS["plan"], *plan["sources"]]),
                            ("FINAL", [PARENT_REFS[k] for k in ("plan", "terminal", "result")] + [claim])):
        receipt = PARENT_REFS[phase]
        parent.archive_verified(receipt, PARENT_REFS["plan"], phase)
        doc = host.read(host.read(receipt)["manifest"])
        members = {entry["path"]: entry["sha256"] for entry in doc["members"]}
        _require(all(members.get(ref["path"]) == ref["sha256"] for ref in required),
                 "EXACT_PARENT_ARCHIVE_MEMBERS:" + phase)
    # The parent producer's original bytes remain in SOURCE. Its current
    # extracted predictive function is independently bound by the replay plan.
    producer = str(host.REPO / "gx1/audit/native_m5_provider_d1_probability_v1.py")
    _require(all(host.file_ref(Path(ref["path"])) == ref for ref in plan["sources"]
                 if ref["path"] != producer), "UNCHANGED_PARENT_DEPENDENCIES")


def preflight():
    """Validate the consumed plan and exact metadata without opening raw arrays."""
    plan, terminal, result = (host.read(PARENT_REFS[k]) for k in ("plan", "terminal", "result"))
    _require(terminal["status"] == "COMPLETE" and terminal["exit_code"] == 0
             and terminal["plan"] == result["plan"] == PARENT_REFS["plan"]
             and terminal["claim"] == result["claim"] and terminal["result"] == PARENT_REFS["result"]
             and terminal["source_unchanged"] is result["source_unchanged"] is True
             and plan["TEST_authorized"] is terminal["test_data_used"] is result["test_data_used"] is False
             and plan["native_training_authorized"] is result["native_training"] is False
             and result["native_model_forwards"] == result["later_fit_calls"] == 0
             and result["fit_calls"] == len(metrics.YEARS)
             and plan["historical_periods"] == [int(y) for y in metrics.YEARS]
             and plan["later_periods"] == list(metrics.MONTHS)
             and set(result["fits"]) == set(result["historical"]) == set(metrics.YEARS)
             and set(result["later"]["monthly"]) == set(metrics.MONTHS), "CONSUMED_FROZEN_PARENT")
    _check_archives(plan, terminal["claim"])
    provider_meta = {role: truth.validate_provider_d1_inputs(refs, role)
                     for role, refs in plan["provider_inputs"].items()}
    later_meta = parent.later.validate_later_inputs(plan["later_inputs"])
    cert, _, layout = parent.features.validate_feature_metadata(plan["target_inputs"])
    _require(layout["names"] == result["train_geometry"]["feature_columns"]
             == result["later_geometry"]["feature_columns"]
             and cert["TEST_rows"] == 0 and cert["M1_used"] is False, "EXACT_PARENT_FEATURE_AXIS")
    frozen = result["fits"]["2025"]
    _require(frozen["fit_validity_end_exclusive_ns"] == parent.links._axis(2025)[0]
             and hashlib.sha256(host.encoded(frozen)).hexdigest() == result["frozen_2025_fold_sha256"],
             "FIXED_FROZEN_2025_VINTAGE")
    return plan, result, provider_meta, later_meta, cert


def _side_decomposition(truth_window, logits, replayed):
    known = truth_window["side_known"]
    y = truth_window["side_up"][known]
    weights = {
        "issue_weighted": np.ones(len(y), dtype=np.float64),
        "equal_provider_bar": metrics.bar_weights(truth_window["target_start_ns"], known)[known],
    }
    report = {}
    for name, w in weights.items():
        archived = replayed[name]
        observed_up = float(np.average(y, weights=w))
        entropy = float(-xlogy(observed_up, observed_up) - xlogy(1.0 - observed_up, 1.0 - observed_up))
        arm_report = {}
        for arm in metrics.ARMS:
            z = logits[arm][known, 1]
            prob = expit(z)
            residual = prob - y
            bias = float(np.average(residual, weights=w))
            centered_error = float(np.average((residual - bias) ** 2, weights=w))
            arm_score = archived["arms"][arm]["side"]
            _require(np.isclose(bias ** 2 + centered_error, arm_score["Brier"],
                                rtol=1e-12, atol=1e-12), "EXACT_BRIER_DECOMPOSITION")
            mean_z = float(np.average(z, weights=w))
            mean_loss = (observed_up * np.logaddexp(0.0, -mean_z)
                         + (1.0 - observed_up) * np.logaddexp(0.0, mean_z))
            level = float(mean_loss - entropy)
            spread = float(np.average(np.logaddexp(0.0, z), weights=w) - np.logaddexp(0.0, mean_z))
            covariance = float(np.average((y - observed_up) * (z - mean_z), weights=w))
            _require(np.isclose(entropy + level + spread - covariance, arm_score["NLL"],
                                rtol=1e-12, atol=1e-12), "EXACT_NLL_DECOMPOSITION")
            arm_report[arm] = {
                "mean_P_UP": float(np.average(prob, weights=w)),
                "mean_UP_error": bias,
                "squared_mean_UP_error": bias ** 2,
                "centered_Brier_error": centered_error,
                "mean_logit": mean_z,
                "NLL_excess_from_mean_logit": level,
                "NLL_logit_dispersion_cost": spread,
                "NLL_label_logit_covariance_credit": covariance,
                **{key: arm_score[key] for key in metrics.SIDE_METRICS},
            }
        candidate = arm_report["candidate"]
        comparisons = {}
        for ref in metrics.REFERENCES:
            base = arm_report[ref]
            level_gain = base["squared_mean_UP_error"] - candidate["squared_mean_UP_error"]
            centered_gain = base["centered_Brier_error"] - candidate["centered_Brier_error"]
            gains = archived["gains"][ref]["side"]
            _require(np.isclose(level_gain + centered_gain, gains["Brier"],
                                rtol=1e-12, atol=1e-12), "EXACT_PAIRED_BRIER_DECOMPOSITION")
            nll_level_gain = base["NLL_excess_from_mean_logit"] - candidate["NLL_excess_from_mean_logit"]
            nll_dispersion_gain = base["NLL_logit_dispersion_cost"] - candidate["NLL_logit_dispersion_cost"]
            nll_covariance_gain = (candidate["NLL_label_logit_covariance_credit"]
                                   - base["NLL_label_logit_covariance_credit"])
            _require(np.isclose(nll_level_gain + nll_dispersion_gain + nll_covariance_gain, gains["NLL"],
                                rtol=1e-12, atol=1e-12), "EXACT_PAIRED_NLL_DECOMPOSITION")
            comparisons[ref] = {**gains, "squared_bias_gain": level_gain, "centered_Brier_gain": centered_gain,
                                "NLL_mean_logit_level_gain": nll_level_gain,
                                "NLL_dispersion_gain": nll_dispersion_gain,
                                "NLL_label_logit_covariance_gain": nll_covariance_gain}
        report[name] = {"observed_UP": observed_up, "observed_entropy": entropy,
                        "arms": arm_report, "candidate_gain": comparisons}
    return report


def _period(X, own, window, fitted, archived):
    forecasts = parent.predict_one(X, own, window, fitted)
    scores = metrics.score_provider(window, forecasts)
    _require(host.encoded(scores) == host.encoded(archived), "EXACT_ARCHIVED_SCORES_BEFORE_DECOMPOSITION")
    return {"support": archived["support"], "side": _side_decomposition(window, forecasts, scores)}


def _historical(plan, archived, provider_meta, certificate, coverage):
    links = parent.links
    arrays = links.load_five_tf_data(plan["target_inputs"], certificate)
    aligned = truth.bind_provider_d1("TRAIN", arrays, truth.load_provider_d1(
        plan["provider_inputs"]["TRAIN"], "TRAIN", provider_meta))
    X, geometry = parent.features.load_features(plan["target_inputs"], arrays["issue_ns"], arrays["source_rows"])
    _require(geometry == archived["train_geometry"], "EXACT_HISTORICAL_FEATURE_MATRIX")
    own = parent._current_d1(arrays)
    periods = {}
    for year, (start, stop) in truth.provider_score_windows("TRAIN").items():
        window = truth.provider_fold_slice(arrays["issue_ns"], aligned, start, stop)
        parent._coverage_guard(window, coverage[year])
        fitted = archived["fits"][year]
        _require(fitted["fit_validity_end_exclusive_ns"] == fitted["score_start_ns"] == start
                 and fitted["score_validity_end_exclusive_ns"] == stop, "STRICT_HISTORICAL_PREFIX")
        periods[year] = _period(X, own, window, fitted, archived["historical"][year])
    return periods


def _later(plan, archived, provider_meta, later_meta, coverage):
    arrays, axis = parent.later.load_later_labels(plan["later_inputs"], later_meta, all_timeframes=True)
    _require(axis == plan["later_axes"], "EXACT_LATER_AXES")
    aligned = truth.bind_provider_d1("DEV", arrays, truth.load_provider_d1(
        plan["provider_inputs"]["DEV"], "DEV", provider_meta))
    X, geometry = parent.features.load_features(
        plan["target_inputs"], arrays["issue_ns"], arrays["source_rows"], later=True)
    _require(geometry == archived["later_geometry"], "EXACT_LATER_FEATURE_MATRIX")
    own = parent._current_d1(arrays)
    frozen = archived["fits"]["2025"]
    months, pooled = parent.later_windows(arrays, aligned, coverage)
    return {"monthly": {month: _period(X, own, window, frozen, archived["later"]["monthly"][month])
                        for month, window in months.items()},
            "pooled": _period(X, own, pooled, frozen, archived["later"]["pooled"])}


def replay(context):
    """Reconstruct the original three forecasts and diagnose their exact known-side comparisons."""
    began = time.monotonic()
    plan, archived, provider_meta, later_meta, cert = context
    refs = payload_refs(plan)
    opens = parent.links.baseline._payload_guard(refs)
    paired = host.read(plan["provider_coverage"])["scores"]["paired_D1_truth"]
    historical = _historical(plan, archived, provider_meta["TRAIN"], cert, paired["TRAIN"]["by_score_period"])
    later = _later(plan, archived, provider_meta["DEV"], later_meta, paired["DEV"]["by_score_period"])
    _require(set(opens) == {ref["path"] for ref in refs.values()} and all(n > 0 for n in opens.values()),
             "EXACT_DECLARED_PAYLOAD_OPENS")
    return {"parent": PARENT_REFS, "historical": historical, "later": later,
            "scope": "Known side given activity on the next fully future provider bar. Equal-provider-bar weighted issue forecasts, with each known bar at unit mass, and the original issue weighting. QUIET and both forms of UNKNOWN stay in the original support counts.",
            "decomposition": ("Brier is squared mean forecast error plus centered error. NLL is observed Bernoulli "
                              "entropy plus excess loss at the mean logit, a softplus Jensen dispersion cost, minus "
                              "label–logit covariance. The algebra uses the same labels; no calibration or new "
                              "forecasts. Rank metrics use original frozen logits."),
            "exact_archived_scores_reproduced": True, "fit_calls": 0, "native_model_forwards": 0,
            "test_data_used": False, "payload_opens": opens, "seconds": time.monotonic() - began}
