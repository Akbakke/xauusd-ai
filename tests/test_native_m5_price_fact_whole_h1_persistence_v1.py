import numpy as np
import pytest

from gx1.audit import native_m5_price_fact_whole_h1_persistence_v1 as persistence


BASE = int(np.datetime64("2021-01-01T00:00", "ns").astype(np.int64))
HOUR = persistence.H1_NS
MINUTE = HOUR // 60


def _provider(starts, hlc):
    start = BASE + np.asarray(starts, dtype=np.int64) * HOUR
    return {"target_start_ns": start, "validity_ns": start + HOUR,
            "hlc": np.asarray(hlc, dtype=np.float64).reshape(-1, 3)}


def test_latest_closed_never_skips_quiet_or_unknown_to_carry_an_old_side():
    provider = _provider([0, 1, 2, 3, 4, 5, 8], [
        [12, 10, 10], [10, 10, 10], [12, 10, 11], [12, 10, 12], [12, 10, 12],
        [12, 10, 10], [np.nan, np.nan, np.nan],
    ])
    issue = BASE + MINUTE * np.array([55, 60, 115, 120, 180, 240, 300, 360, 475, 535], dtype=np.int64)
    scale = np.array([0, 2, 2, np.nan, 1, np.nan, 2, 0, 3, 2], dtype=np.float64)
    available = np.where(np.isfinite(scale), issue, -1)
    result = persistence.project(issue, provider, activity_scale=scale, scale_available_ns=available)
    np.testing.assert_array_equal(result["state"], [
        persistence.STRUCTURAL_UNAVAILABLE, persistence.DOWN, persistence.DOWN, persistence.QUIET,
        persistence.ACTIVE_SIDE_UNKNOWN, persistence.ACTIVITY_UNKNOWN, persistence.UP, persistence.DOWN,
        persistence.QUIET, persistence.DOWN,
    ])
    np.testing.assert_array_equal(result["provider_start_ns"], [-1, *[BASE + i * HOUR for i in (0, 0, 1, 2, 3, 4, 5, 5, 5)]])
    np.testing.assert_array_equal(result["provider_close_ns"], [-1, *[BASE + i * HOUR for i in (1, 1, 2, 3, 4, 5, 6, 6, 6)]])
    assert set(result) == set(persistence.PROJECTED_KEYS)
    assert not any(value.flags.writeable for value in result.values())
    assert issue.flags.writeable
    prediction = persistence.forecast(result, 0.42)
    probability = prediction["side_probability"]
    np.testing.assert_array_equal(probability, [0.42, 0.42 / 2, 0.42 / 2, 0.42, 0.42, 0.42,
                                               (1 + 0.42) / 2, 0.42 / 2, 0.42, 0.42 / 2])
    np.testing.assert_array_equal(prediction["side_logit"], np.log(probability) - np.log1p(-probability))
    assert set(prediction) == set(persistence.FORECAST_KEYS)
    assert all(value.dtype == np.float64 and not value.flags.writeable for value in prediction.values())


def test_missing_provider_prefix_is_structural_even_with_causal_atr():
    issues = BASE + MINUTE * np.array([5, 10], dtype=np.int64)
    result = persistence.project(issues, _provider([], []), activity_scale=np.ones(2), scale_available_ns=issues)
    np.testing.assert_array_equal(result["provider_close_ns"], [-1, -1])
    np.testing.assert_array_equal(result["state"], [persistence.STRUCTURAL_UNAVAILABLE] * 2)
    np.testing.assert_array_equal(persistence.forecast(result, 0.52)["side_probability"], [0.52, 0.52])


def test_rejects_future_atr_broken_provider_clock_and_bad_selected_hlc():
    issue = BASE + np.array([HOUR], dtype=np.int64)
    provider = _provider([0], [[12, 10, 10]])
    with pytest.raises(ValueError, match="CAUSAL_ATR_SCALE"):
        persistence.project(issue, provider, activity_scale=np.ones(1), scale_available_ns=issue + 1)
    provider["validity_ns"][0] -= MINUTE
    with pytest.raises(ValueError, match="PROVIDER_H1_CLOCK"):
        persistence.project(issue, provider, activity_scale=np.ones(1), scale_available_ns=issue)
    provider["validity_ns"][0] += MINUTE
    provider["hlc"][0, 2] = 13
    with pytest.raises(ValueError, match="CLOSED_PROVIDER_FINITE_HLC"):
        persistence.project(issue, provider, activity_scale=np.ones(1), scale_available_ns=issue)


def test_forecast_rejects_projected_close_after_issue_and_invalid_prior():
    issue = BASE + np.array([HOUR], dtype=np.int64)
    provider = _provider([0], [[12, 10, 10]])
    result = persistence.project(issue, provider, activity_scale=np.ones(1), scale_available_ns=issue)
    with pytest.raises(ValueError, match="PROJECTED_CAUSAL_CLOCK"):
        persistence.forecast({**result, "provider_close_ns": result["provider_close_ns"] + HOUR}, 0.4)
    with pytest.raises(ValueError, match="TRAIN_PRIOR"):
        persistence.forecast(result, np.nan)
