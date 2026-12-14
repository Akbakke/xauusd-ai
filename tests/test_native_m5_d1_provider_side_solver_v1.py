import numpy as np
import pytest
from scipy.optimize import OptimizeResult
from scipy.special import expit

from gx1.audit import native_m5_d1_provider_side_solver_v1 as solver


def _data(width):
    rng = np.random.default_rng(731)
    x = rng.normal(size=(25, width)).astype(np.float32)
    rows = np.asarray([0, 2, 4, 5, 8, 9, 10, 12, 14, 15, 16, 19, 22, 23], dtype=np.int64)
    offset = rng.normal(scale=0.7, size=len(rows))
    up = rng.random(len(rows)) > 0.5
    bars = np.repeat(np.arange(101, 107, dtype=np.int64), [4, 1, 2, 3, 1, 3])
    return x, rows, offset, up, bars


@pytest.mark.parametrize("width", [640, 2947])
def test_certified_side_uses_exact_known_bar_weighted_scaler(width, monkeypatch):
    x, rows, offset, up, bars = _data(width)
    monkeypatch.setattr(solver.feature, "MODEL_CHUNK", 7)
    monkeypatch.setattr(solver.base, "BLOCK_ROWS", 4)
    data_before = x.copy()
    fitted = solver.fit_side(x, rows, offset, up, bars)
    witness = fitted["fit"]
    side = witness["heads"]["side"]
    assert witness["converged"] is witness["optimizer_success"] is side["gradient_certificate_passed"] is True
    assert witness["certificate_status"] == "COMPLETE" and set(witness["heads"]) == {"side"}
    assert side["known_provider_bars"] == 6 and side["weight_mass"] == pytest.approx(6.0)
    assert solver.solver_contract()["deadline_seconds"] == 75

    _, inverse, counts = np.unique(bars, return_inverse=True, return_counts=True)
    weights = 1.0 / counts[inverse]
    archived_scaler = solver.provider._scale_fit(x, rows, weights)
    np.testing.assert_array_equal(fitted["prefix"]["mean"], archived_scaler.mean_)
    np.testing.assert_array_equal(fitted["prefix"]["scale"], archived_scaler.scale_)

    coef = np.asarray(fitted["coefficients"])
    design = ((x[rows].astype(np.float64) - archived_scaler.mean_) / archived_scaler.scale_).astype(np.float32)
    proper = offset + design.astype(np.float64) @ coef
    normalized = weights / weights.sum()
    independent_gradient = design.T.astype(np.float64) @ (normalized * (expit(proper) - up)) + coef
    assert np.max(np.abs(independent_gradient)) == pytest.approx(side["certified_gradient_inf_norm"], abs=1e-14)
    assert np.dot(normalized, np.logaddexp(0.0, np.where(up, -proper, proper))) == pytest.approx(side["NLL"])

    predicted = solver.predict_side(x, rows, fitted)
    assert predicted.dtype == np.float64
    np.testing.assert_allclose(offset + predicted, proper, rtol=1e-14, atol=1e-14)
    np.testing.assert_array_equal(x, data_before)


def test_both_classes_and_positive_verified_bars_required():
    x, rows, offset, up, bars = _data(6)
    with pytest.raises(ValueError, match="BOTH_KNOWN_SIDE_LABELS"):
        solver.fit_side(x, rows, offset, np.ones_like(up), bars)
    broken = bars.copy()
    broken[2] = 0
    with pytest.raises(ValueError, match="EXACT_VERIFIED_PROVIDER_BARS"):
        solver.fit_side(x, rows, offset, up, broken)
    with pytest.raises(ValueError, match="EXACT_CHRONOLOGICAL_ROWS"):
        solver.fit_side(x, rows[::-1], offset, up, bars)
    with pytest.raises(ValueError, match="C_CONTIGUOUS_F32_FEATURES"):
        solver.fit_side(x.astype(np.float64), rows, offset, up, bars)


def test_reported_solver_success_cannot_override_the_independent_f64_certificate(monkeypatch):
    x, rows, offset, up, bars = _data(8)

    def false_success(_objective, start, **_options):
        return OptimizeResult(x=np.full_like(start, 5.0), jac=np.zeros_like(start),
                              success=True, status=0, message="synthetic success", nit=1, nfev=2)

    monkeypatch.setattr(solver, "minimize", false_success)
    fitted = solver.fit_side(x, rows, offset, up, bars)
    assert fitted["fit"]["optimizer_success"] is True
    assert fitted["fit"]["certificate_status"] == "COMPLETE"
    assert fitted["fit"]["heads"]["side"]["gradient_certificate_passed"] is False
    assert fitted["fit"]["converged"] is False
    with pytest.raises(ValueError, match="EXACT_CONVERGED_FROZEN_FIT"):
        solver.predict_side(x, rows, fitted)
