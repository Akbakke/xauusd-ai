from copy import deepcopy

import numpy as np
import pytest
from scipy.special import expit

from gx1.audit import native_m5_frozen_side_issue_predict_v1 as predictor


def _fixture():
    gen = np.random.default_rng(28)
    count = 13
    heads = len(predictor.TIMEFRAMES)
    width = predictor.WARM_WIDTH
    latent_width = predictor.side.WIDTH * heads
    axis = {
        "issue_ns": np.int64(predictor.FIT_CUTOFF_NS) + np.arange(count, dtype=np.int64) * predictor.state_owner.TICK_NS,
        "source_rows": np.arange(200, 200 + count, dtype=np.int64),
    }
    state = gen.integers(0, 5, size=(count, heads), dtype=np.int8)
    state[0] = 0
    state[1] = np.arange(heads)
    current = {
        **axis, "current_activity_known": state != 0, "current_activity": state >= 2,
        "current_direction_known": state >= 3, "current_up": state == 4,
    }

    def fit(columns):
        scale = gen.uniform(0.4, 2.0, columns)
        return {
            "prefix": {"mean": gen.normal(size=columns).tolist(), "scale": scale.tolist()},
            "coefficients": gen.normal(scale=0.003, size=(columns, heads)).tolist(),
        }

    warm = fit(width)
    ordered = fit(latent_width)
    tables = {}
    for i, tf in enumerate(predictor.TIMEFRAMES):
        tables[tf] = {
            "activity_prior": None if tf == "D1" else -0.4 + i * 0.2,
            "activity_persistence": None if tf == "D1" else np.linspace(-0.4, 0.7, 5) + i * 0.1,
            "side_prior": 0.05 * i,
            "side_persistence": np.linspace(-0.2, 0.4, 5) + i * 0.05,
            "side_by_code": gen.uniform(-0.5, 0.5, np.prod(predictor.state_model.CODE_SHAPE)),
        }

    frozen = {
        "warm_fold": {"fit_normalization": warm["prefix"], "coefficients": warm["coefficients"]},
        "ordered_fit": ordered, "tables": tables, "feature_columns": [f"feature_{i}" for i in range(width)],
    }
    warm_rows = gen.normal(size=(count, width)).astype(np.float32)
    latent_rows = gen.normal(size=(count, heads, predictor.side.WIDTH)).astype(np.float32)
    return current, warm_rows, latent_rows, axis, frozen, state


def _forecast(current, warm, latent, axis, frozen):
    return predictor.forecast(current, warm, latent, warm_axis=axis, native_axis=axis,
                              warm_columns=frozen["feature_columns"], frozen=frozen)


def test_exact_rolling_five_tf_side_batch_and_conditional_joint():
    current, warm, latent, axis, frozen, state = _fixture()
    batch = _forecast(current, warm, latent, axis, frozen)
    np.testing.assert_array_equal(batch["state_codes"], state)
    assert batch["lead_minutes"] == (5, 15, 60, 240, 1440)
    assert batch["joint_class_axis"] == ("QUIET", "DOWN", "UP")
    frozen_warm = frozen["warm_fold"]
    ordered = frozen["ordered_fit"]

    def archived_residual(data, statistics, coefficients):
        # The original warm and ordered readouts round standardized values to F32
        # before the F64 optimizer product.
        scaled = ((data.astype(np.float64) - statistics["mean"]) / statistics["scale"]).astype(np.float32)
        zero = np.zeros((len(data), len(predictor.TIMEFRAMES)), dtype=np.float64)
        return predictor.readout.optimizer.predict_residual(scaled, zero, np.asarray(coefficients))

    warm_eta = archived_residual(warm, frozen_warm["fit_normalization"], frozen_warm["coefficients"])
    side_eta = archived_residual(latent.reshape(len(warm), -1), ordered["prefix"], ordered["coefficients"])
    codes = np.ravel_multi_index(state.T, predictor.state_model.CODE_SHAPE)
    for i, tf in enumerate(predictor.TIMEFRAMES):
        t = frozen["tables"][tf]
        candidate, prior, persistence = (batch["forecasts"][tf][arm] for arm in predictor.ARMS)
        np.testing.assert_array_equal(candidate["conditional_up_logit"], t["side_by_code"][codes] + (warm_eta + side_eta)[:, i])
        np.testing.assert_array_equal(persistence["conditional_up_logit"], t["side_persistence"][state[:, i]])
        np.testing.assert_array_equal(prior["conditional_up_logit"], t["side_prior"])
        for arm in (candidate, prior, persistence):
            assert np.isfinite(arm["conditional_up"][0])
            if tf == "D1":
                assert arm["status"] == "SIDE_ONLY"
                assert arm["joint_log_probability"] is arm["activity_logit"] is arm["activity_probability"] is None
            else:
                assert arm["status"] == "JOINT"
                logits = arm["joint_log_probability"]
                probability = np.exp(logits)
                np.testing.assert_allclose(probability.sum(axis=1), 1.0, rtol=0, atol=3e-16)
                a, s = expit(arm["activity_logit"]), arm["conditional_up"]
                np.testing.assert_allclose(probability, np.column_stack((1 - a, a * (1 - s), a * s)))
        if tf != "D1":
            np.testing.assert_array_equal(candidate["activity_logit"], t["activity_persistence"][state[:, i]])
            np.testing.assert_array_equal(candidate["activity_logit"], persistence["activity_logit"])
            np.testing.assert_array_equal(prior["activity_logit"], t["activity_prior"])

    # Preserve the origin states and their numeric forecasts without requiring a
    # future target. A different BLAS batch geometry can change low-order bits.
    for i in (0, 1, len(warm) - 1):
        current_row = {key: value[i:i + 1] for key, value in current.items()}
        axis_row = {key: value[i:i + 1] for key, value in axis.items()}
        single = _forecast(current_row, warm[i:i + 1], latent[i:i + 1], axis_row, frozen)
        for tf in predictor.TIMEFRAMES:
            np.testing.assert_allclose(single["forecasts"][tf]["candidate"]["conditional_up_logit"],
                                       batch["forecasts"][tf]["candidate"]["conditional_up_logit"][i:i + 1],
                                       rtol=0, atol=2e-15)


def test_side_projection_preserves_residual_addition_order(monkeypatch):
    current, warm, latent, axis, frozen, _ = _fixture()
    for table in frozen["tables"].values():
        table["side_by_code"][:] = 1e16

    def residual(x, rows, weights):
        value = -1e16 if x.shape[1] == predictor.WARM_WIDTH else 1.0
        return np.full((len(rows), len(predictor.TIMEFRAMES)), value, dtype=np.float64)

    monkeypatch.setattr(predictor.readout, "_correction", residual)
    output = _forecast(current, warm, latent, axis, frozen)
    for tf in predictor.TIMEFRAMES:
        np.testing.assert_array_equal(output["forecasts"][tf]["candidate"]["conditional_up_logit"], 0.0)


def test_rejects_wrong_source_axis_layout_and_inconsistent_current_masks():
    current, warm, latent, axis, frozen, _ = _fixture()
    different = {**axis, "source_rows": axis["source_rows"] + 1}
    with pytest.raises(ValueError, match="EXACT_NATIVE_JOIN"):
        predictor.forecast(current, warm, latent, warm_axis=axis, native_axis=different,
                           warm_columns=frozen["feature_columns"], frozen=frozen)
    with pytest.raises(ValueError, match="EXACT_WARM_FEATURE_LAYOUT"):
        predictor.forecast(current, warm, latent, warm_axis=axis, native_axis=axis,
                           warm_columns=frozen["feature_columns"][::-1], frozen=frozen)
    with pytest.raises(ValueError, match="EXACT_ISSUE_STATE_SCHEMA"):
        _forecast({**current, "state_activity": current["current_activity"]}, warm, latent, axis, frozen)
    inconsistent = deepcopy(current)
    inconsistent["current_up"][0, 0] = True
    with pytest.raises(ValueError, match="EXACT_CURRENT_STATE_MASKS"):
        _forecast(inconsistent, warm, latent, axis, frozen)
