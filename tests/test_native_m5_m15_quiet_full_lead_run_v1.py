import copy

import numpy as np
import pytest

from gx1.audit import native_m5_m15_quiet_full_lead_run_v1 as run
from gx1.audit import native_m5_turn_quiet_readout_score_v1 as original_score
from tests.test_native_m5_turn_quiet_readout_score_v1 import ROWS, _case


def test_frozen_arms_and_masks_match_archive_before_scoring_changed_readout():
    labels, reference, eta = _case()
    archived = original_score.score_targets(labels, reference, eta)["timeframes"]["M15"]["QUIET"]
    anchor = eta["quiet"][:, run.M15]
    full = np.where(labels["state_activity"][:, run.M15, run.score.NATIVE], -4.0, 4.0)
    matched_labels = {key: labels[key] for key in run.score.SCORE_KEYS}

    comparison = run.compare(matched_labels, reference, anchor, full, archived)
    assert comparison["archive_checks"] == 1743
    scores = comparison["scores"]
    assert scores["pooled"]["support"]["known_count"] == ROWS * len(run.score.HORIZONS) - 1
    assert scores["native_query"]["support"]["known_count"] == ROWS
    assert scores["native_UP"]["support"]["positive_count"] == 1
    assert scores["native_DOWN"]["support"]["positive_count"] == 2
    assert scores["native_UNKNOWN"]["support"]["known_count"] == 1
    assert scores["native_UNKNOWN"]["full_lead"]["AUC"] is None
    assert scores["pooled"]["full_lead"]["NLL"] < scores["pooled"]["references"]["native"]["NLL"]
    assert scores["native_query"]["full_lead"]["AUC"] == 1.0

    wrong_archive = copy.deepcopy(archived)
    wrong_archive["by_lead_minutes"]["1440"]["arms"]["candidate"]["NLL_sum"] += 1.0
    with pytest.raises(ValueError, match="ARCHIVED_PROPER_SUM:1440:native:NLL_sum"):
        run.compare(matched_labels, reference, anchor, full, wrong_archive)


@pytest.mark.parametrize(
    ("scope", "metric", "candidate"),
    [
        ("pooled", "Brier", 0.4),
        ("native_query", "NLL", 0.9),
        ("native_UP", "positive_AP", None),
        ("native_DOWN", "negative_AP", 0.5),
    ],
)
def test_per_reference_gate_requires_strict_both_class_rank_and_proper_scores(scope, metric, candidate):
    reference = {"NLL": 0.8, "Brier": 0.4, "AUC": 0.6, "positive_AP": 0.5, "negative_AP": 0.5}
    better = {"NLL": 0.6, "Brier": 0.3, "AUC": 0.7, "positive_AP": 0.6, "negative_AP": 0.6}
    comparison = {"scores": {
        scope: {"full_lead": better.copy(), "references": {"native": reference}}
        for scope in ("pooled", "native_query", "native_UP", "native_DOWN")
    }}
    comparison["scores"]["native_UNKNOWN"] = {"full_lead": {}, "references": {"native": {}}}
    assert run.passes(comparison, "native")
    comparison["scores"][scope]["full_lead"][metric] = candidate
    assert not run.passes(comparison, "native")


def test_changed_cell_only_affects_m15_quiet_and_keeps_original_fit_bytes():
    model = run.readout.model
    heads = len(model.HEAD_ORDER)
    coefficients = np.arange(run.WIDTH * heads, dtype=np.float64).reshape(run.WIDTH, heads) / 100
    digest = model.base.coefficient_sha256(coefficients)
    original = {
        "fit": {
            "schema_version": model.SCHEMA,
            "coefficients": coefficients.tolist(),
            "prefix": {"mean": [0.25] * run.WIDTH, "scale": [2.0] * run.WIDTH},
            "fit": {"coefficients_sha256": digest},
        },
        "reference": {"fit_axis": {"common_mature_issue_rows": 2}},
    }
    before = copy.deepcopy(original)
    new_column = np.full(run.WIDTH, -0.25)
    frozen = {"converged": True, "coefficients": new_column.tolist(),
              "coefficients_sha256": model.base.coefficient_sha256(new_column)}
    revised = run.changed_cell(original, frozen)

    assert original == before
    assert revised["reference"] is original["reference"]
    assert revised["fit"]["prefix"] is original["fit"]["prefix"]
    expected = coefficients.copy()
    expected[:, model.HEAD_ORDER.index(("quiet", "M15"))] = new_column
    np.testing.assert_array_equal(revised["fit"]["coefficients"], expected)
    assert revised["fit"]["fit"]["coefficients_sha256"] == model.base.coefficient_sha256(expected) != digest

    x = np.full((2, run.WIDTH), 0.75, dtype=np.float32)
    rows = np.arange(len(x), dtype=np.int64)
    old_eta = model.predict_residual(x, rows, original["fit"])
    new_eta = model.predict_residual(x, rows, revised["fit"])
    np.testing.assert_array_equal(old_eta["turn_hazard"], new_eta["turn_hazard"])
    other = np.arange(old_eta["quiet"].shape[1]) != run.M15
    np.testing.assert_array_equal(old_eta["quiet"][:, other], new_eta["quiet"][:, other])
    assert np.all(old_eta["quiet"][:, run.M15] != new_eta["quiet"][:, run.M15])

    with pytest.raises(ValueError, match="CONVERGED_FROZEN_FIT"):
        run.changed_cell(original, {**frozen, "converged": False})
    with pytest.raises(ValueError, match="CONVERGED_FROZEN_FIT"):
        run.changed_cell(original, {**frozen, "coefficients_sha256": "0" * 64})


def test_gate_for_rank_preserving_calibration_and_native_only_archive():
    reference = {"NLL": 0.8, "Brier": 0.4, "AUC": 0.6, "positive_AP": 0.5, "negative_AP": 0.5}
    mapped = {**reference, "NLL": 0.7, "Brier": 0.3}
    native = {"full_lead": mapped, "references": {"structural_raw": reference, "legacy": reference}}
    comparison = {"scores": {scope: native for scope in ("native_query", "native_UP", "native_DOWN")}}
    comparison["scores"]["pooled"] = {"full_lead": mapped, "references": {"structural_raw": reference}}

    assert run.passes(comparison, "structural_raw", rank_parity=True)
    assert not run.passes(comparison, "structural_raw")
    assert not run.passes(comparison, "legacy", whole_curve=False)
    mapped["AUC"] = 0.7
    mapped["positive_AP"] = 0.6
    mapped["negative_AP"] = 0.6
    assert run.passes(comparison, "legacy", whole_curve=False)
    assert not run.passes(comparison, "structural_raw", rank_parity=True)
