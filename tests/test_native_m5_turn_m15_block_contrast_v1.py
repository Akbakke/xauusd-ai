import numpy as np
import pytest

from gx1.audit import native_m5_turn_m15_block_contrast_v1 as contrast


def _fixture():
    rng = np.random.default_rng(654)
    x = rng.normal(size=(17, contrast.WIDTH)).astype(np.float32)
    rows = np.array([1, 3, 5, 9, 13], dtype=np.int64)
    shape = (x.shape[1], len(contrast.readout.HEAD_ORDER))
    coef = rng.normal(scale=0.01, size=shape)
    mean, scale = rng.normal(size=contrast.WIDTH), rng.uniform(0.5, 2.0, size=contrast.WIDTH)
    cell = {"fit": {
        "schema_version": contrast.readout.SCHEMA, "coefficients": coef.tolist(),
        "prefix": {"mean": mean.tolist(), "scale": scale.tolist()},
        "fit": {"coefficients_sha256": contrast.readout.base.coefficient_sha256(coef)},
    }}
    return x, rows, coef, mean, scale, cell


def test_projection_keeps_owner_all_and_matches_each_literal_zeroed_block():
    x, rows, coef, mean, scale, cell = _fixture()
    before = x.copy()
    result = contrast.project(x, rows, cell)
    arms = result["eta_by_arm"]
    actual = contrast.readout.predict_residual(x, rows, cell["fit"])["turn_hazard"][:, contrast.TF_INDEX]
    np.testing.assert_array_equal(arms["all"], actual)
    assert result["full_eta_owner_max_abs"] == 0.0
    assert result["projection_closure_max_abs"] < 1e-12
    np.testing.assert_array_equal(x, before)

    standardized = ((x[rows].astype(np.float64) - mean) / scale).astype(np.float32).astype(np.float64)
    w = coef[:, contrast.TF_INDEX]
    stats = contrast.block_effects(arms)
    for i, tf in enumerate(contrast.TIMEFRAMES):
        columns = slice(i * contrast.BLOCK_WIDTH, (i + 1) * contrast.BLOCK_WIDTH)
        omitted = standardized.copy()
        omitted[:, columns] = 0.0
        block = standardized[:, columns] @ w[columns]
        np.testing.assert_allclose(arms[f"without_{tf}"], omitted @ w, rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(result["block_eta"][tf], block, rtol=1e-14, atol=1e-14)
        assert stats[tf]["mean"] == pytest.approx(block.mean())
        assert stats[tf]["variance"] == pytest.approx(block.var())
        assert stats[tf]["rms"] == pytest.approx(np.sqrt(np.mean(np.square(block))))


def test_projection_rejects_bad_geometry_and_untouched_coefficient_digest():
    x, rows, _, _, _, cell = _fixture()
    with pytest.raises(ValueError, match="EXACT_FIVE_FUSED_BLOCKS"):
        contrast.project(x[:, :-1], rows, cell)
    with pytest.raises(ValueError, match="C_F32_REPRESENTATION"):
        contrast.project(x.astype(np.float64), rows, cell)
    cell["fit"]["coefficients"][0][contrast.TF_INDEX] += 0.01
    with pytest.raises(ValueError, match="EXACT_FROZEN_RESIDUAL"):
        contrast.project(x, rows, cell)


def test_month_orchestrator_gates_original_archive_and_keeps_known_start_support(monkeypatch):
    _, rows, _, _, _, cell = _fixture()
    cell["reference"] = object()
    use = np.array([True, False, True, False, True])
    issue = np.arange(np.datetime64("2026-04-01"), np.datetime64("2026-04-06")).astype("datetime64[ns]").astype(np.int64)
    known = np.zeros((len(rows), len(contrast.TIMEFRAMES)), dtype=bool)
    known[:, contrast.TF_INDEX] = use
    labels = {"issue_ns": issue, "issue_direction_known": known}
    control = np.arange(len(rows), dtype=np.float64)
    eta = {"all": control, **{a: np.zeros_like(control) for a in contrast.ARMS[1:]}}
    archive = {"rows": len(rows), "timeframes": {contrast.TF: {"first_turn": object()}}}
    scored = {"rows": len(rows), "first_turn": {}}

    def score(actual_labels, reference, actual_eta):
        assert actual_labels is labels and reference is cell["reference"] and actual_eta is eta
        return scored

    def verify(report, archived_first_turn):
        assert report is scored and archived_first_turn is archive["timeframes"][contrast.TF]["first_turn"]
        return 1761

    monkeypatch.setattr(contrast.scoring, "score_month", score)
    monkeypatch.setattr(contrast.scoring, "verify_archived", verify)
    result = contrast.analyze(labels, cell, archive, eta)
    assert result["archived_replay_checks"] == 1761
    assert result["month"] == "2026-04"
    assert result["block_eta"]["all_issues"]["M15"]["rows"] == 5
    assert result["block_eta"]["known_start_direction"]["M15"]["rows"] == 3
    assert result["block_eta"]["known_start_direction"]["M15"]["variance"] == pytest.approx(control[use].var())

    labels["issue_ns"][-1] = np.datetime64("2026-05-01", "ns").astype(np.int64)
    with pytest.raises(ValueError, match="EXACT_SINGLE_CALENDAR_MONTH"):
        contrast.analyze(labels, cell, archive, eta)
