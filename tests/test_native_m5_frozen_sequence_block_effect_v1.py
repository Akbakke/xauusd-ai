import numpy as np
import pytest

from gx1.audit import native_m5_frozen_sequence_block_effect_v1 as effect


def _inputs():
    rng = np.random.default_rng(924)
    matrix = rng.normal(loc=3, size=(12, effect.WIDTH)).astype(np.float32)
    mean = rng.normal(loc=3, size=effect.WIDTH)
    scale = rng.uniform(0.5, 2.5, size=effect.WIDTH)
    coefficients = rng.normal(size=(effect.WIDTH, len(effect.BLOCKS)))
    rows = np.asarray([0, 2, 3, 5, 8, 9, 11], dtype=np.int64)
    fitted = {"prefix": {"mean": mean.tolist(), "scale": scale.tolist()},
              "coefficients": coefficients.tolist()}
    return matrix, rows, fitted


def test_all_omissions_match_explicit_fit_mean_and_keep_all_heads(monkeypatch):
    x, rows, fitted = _inputs()
    original = x.copy()
    monkeypatch.setattr(effect.paired.feature, "MODEL_CHUNK", 3)
    monkeypatch.setattr(effect.paired.optimizer, "BLOCK_ROWS", 2)

    def fit_forbidden(*_args, **_kwargs):
        raise AssertionError("Frozen readout must not fit")

    monkeypatch.setattr(effect.paired.optimizer, "fit_residual", fit_forbidden)
    full_correction = effect.paired._correction
    expected = full_correction(x, rows, fitted)
    full_inputs = []
    standardization_rows = []
    standardize = effect.paired.feature._standardize

    def observed_full(matrix, selected, saved):
        assert matrix is x and selected is rows and saved is fitted
        full_inputs.append(True)
        return full_correction(matrix, selected, saved)

    def observed_standardization(matrix, selected, scaler):
        standardization_rows.append(selected.tolist())
        return standardize(matrix, selected, scaler)

    with monkeypatch.context() as tracking:
        tracking.setattr(effect.paired, "_correction", observed_full)
        tracking.setattr(effect.paired.feature, "_standardize", observed_standardization)
        result = effect.block_corrections(x, rows, fitted)

    assert full_inputs == [True]
    assert standardization_rows == [[0, 2, 3], [5, 8, 9], [11]] * 2
    assert tuple(result) == effect.VARIANTS
    assert all(v.shape == (len(rows), 5) and v.dtype == np.float64 for v in result.values())
    np.testing.assert_array_equal(result["full"], expected)
    np.testing.assert_array_equal(x, original)

    for index, block in enumerate(effect.BLOCKS):
        columns = slice(index * effect.readout.WIDTH, (index + 1) * effect.readout.WIDTH)
        normalized = ((x[rows].astype(np.float64) - fitted["prefix"]["mean"])
                      / fitted["prefix"]["scale"]).astype(np.float32)
        normalized[:, columns] = 0.0
        for start in range(0, len(rows), effect.paired.feature.MODEL_CHUNK):
            take = slice(start, start + effect.paired.feature.MODEL_CHUNK)
            wanted = effect.paired.optimizer.predict_residual(
                normalized[take], np.zeros_like(expected[take]), np.asarray(fitted["coefficients"]),
            )
            np.testing.assert_array_equal(result[block][take], wanted)
        assert not np.allclose(result[block], expected)


def test_invalid_axes_and_invalid_frozen_parameters_fail_closed():
    x, rows, fitted = _inputs()
    with pytest.raises(ValueError, match="EXACT_FLAT_C_F32_CACHE_ARM"):
        effect.block_corrections(x.astype(np.float64), rows, fitted)
    with pytest.raises(ValueError, match="EXACT_FLAT_C_F32_CACHE_ARM"):
        effect.block_corrections(np.asfortranarray(x), rows, fitted)
    with pytest.raises(ValueError, match="EXACT_CHRONOLOGICAL_ROWS"):
        effect.block_corrections(x, rows[::-1], fitted)
    with pytest.raises(ValueError, match="EXACT_CHRONOLOGICAL_ROWS"):
        effect.block_corrections(x, rows + 1, fitted)
    fitted["prefix"]["scale"][0] = 0.0
    with pytest.raises(ValueError, match="EXACT_PREFIX_TRANSFORM"):
        effect.block_corrections(x, rows, fitted)
