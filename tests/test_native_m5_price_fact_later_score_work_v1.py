"""Synthetic monthly outcome and sealed-forecast route checks for Jan–May AUX0."""

from types import SimpleNamespace

import numpy as np
import pytest

from gx1.audit import native_m5_h1_m5_later_dev_v1 as later
from gx1.audit.native_m5_full_direction_study_v1 import _publish_direction_path_npz
from gx1.audit import native_m5_price_fact_later_score_work_v1 as work
from gx1.audit import native_m5_price_fact_order_scores_v1 as scores
from gx1.audit import native_m5_price_fact_persistence_v1 as persistence
from gx1.contracts import native_m5_price_fact_targets_v1 as facts
from tests.test_native_m5_price_fact_frozen_side_readout_work_v1 import _headers
from tests.test_native_m5_price_fact_persistence_work_v1 import _metadata, _synthetic_truth


TICK = facts.TICK_NS
DAY = 288 * TICK


@pytest.fixture
def prices():
    train = _synthetic_truth()
    stats = _metadata(train)["price_fact_fit_statistics"]
    projected = persistence.project_backward_states(
        train["issue_ns"], train["source_rows"], train["issue_close_price"], train["issue_ns"],
        source_upper_ns=stats["fit_cutoff_ns"],
    )
    fitted = persistence.fit_price_persistence(projected, train, stats)
    # The final +24h endpoint is one M5 tick before each month's end.
    # +15 and +240 are absent from every month.
    issue = np.array(later.MONTH_EDGES[1:], dtype=np.int64) - DAY - TICK
    clock = (issue[:, None] + np.array([0, 1, 12, 288], dtype=np.int64) * TICK).ravel()
    price = np.array([[100., 100., 100. + side, 100. - side] for side in (1, -1, 1, -1, 1)]).ravel()
    source = np.arange(900, 900 + len(clock), dtype=np.int64)
    return SimpleNamespace(issue=issue, clock=clock, price=price, source=source, stats=stats, fitted=fitted)


def test_outcomes_preserve_exact_zero_and_leave_clock_gaps_unknown(prices):
    truth = work.project_truth(prices.clock, prices.source, prices.price, prices.issue,
                               source_upper_ns=later.UPPER_NS)
    n = len(prices.issue)
    np.testing.assert_array_equal(truth["source_rows"], prices.source[::4])
    np.testing.assert_array_equal(truth["issue_close_price"], np.full(n, 100.0))
    np.testing.assert_array_equal(truth["net_price_known"], np.tile([True, False, True, False, True], (n, 1)))
    np.testing.assert_array_equal(truth["net_change_bps"][:, 0], np.zeros(n))
    assert np.isnan(truth["net_change_bps"][:, [1, 3]]).all()
    np.testing.assert_array_equal(truth["net_change_bps"][:, 2], [100., -100., 100., -100., 100.])
    np.testing.assert_array_equal(truth["net_change_bps"][:, 4], [-100., 100., -100., 100., -100.])


def test_outcome_due_exactly_at_month_maturity_cutoff_is_rejected():
    cutoff = later.MONTH_EDGES[1]
    clock = np.array([cutoff - DAY, cutoff], dtype=np.int64)
    with pytest.raises(ValueError, match="LATER_SCORE_MONTHLY_MATURITY_AND_SOURCE"):
        work.project_truth(clock, np.array([1, 2], dtype=np.int64), np.array([100., 101.]),
                           clock[:1], source_upper_ns=later.UPPER_NS)


def _bindings(prices):
    references = {
        "native_close": {"path": "/synthetic/NATIVE.parquet", "sha256": "1" * 64},
        "later_capture": {"path": "/synthetic/CAPTURE.npz", "sha256": "2" * 64},
        "causal_packet": {"path": "/synthetic/CAUSAL.npz", "sha256": "3" * 64},
    }
    packet = persistence.project_backward_states(
        prices.clock, prices.source, prices.price, prices.issue, source_upper_ns=later.UPPER_NS,
    )
    n, width = len(prices.issue), 2
    captured = {**{key: packet[key] for key in scores.AXES}, "hidden": np.ones((n, width), np.float32),
                **{key: np.zeros((n, len(facts.PRICE_FACT_HORIZONS)), np.float32)
                   for key in (scores.UP, scores.NONZERO)}}
    captured[scores.NONZERO][0, work.LEAD_COLUMNS[0]] = np.float32(-0.0)
    headers = _headers(captured)
    fitted_reader = {
        "prefix": {"rows": work.readout_work.TRAIN_ROWS, "mean": [0.] * width, "scale": [1.] * width},
        "coefficients": np.zeros((width, len(work.LEAD_MINUTES))).tolist(),
        "fit": {"converged": True, "heads": {str(lead): {} for lead in work.LEAD_MINUTES}, "solver": {}},
    }
    reader = {"lead_minutes": list(work.LEAD_MINUTES), "fit_statistics_sha256": prices.stats["contract_sha256"],
              "fit": fitted_reader}
    metadata = {
        "capture_axis": {"rows": n, **{key + "_sha256": headers[key]["sha256"] for key in scores.AXES}},
        "capture_headers": headers, "causal_headers": _headers(packet),
        "fit_statistics": prices.stats, "frozen_persistence": prices.fitted,
        "original_reader": facts._seal({**reader, "schema": work.readout.SCHEMA}),
        "offset_reader": facts._seal({**reader, "schema": work.offset.SCHEMA,
                                     "frozen_persistence_sha256": prices.fitted["contract_sha256"],
                                     **{key: prices.stats[key] for key in persistence.FIT_AXIS_KEYS}}),
        "native_metadata": {},
    }
    return references, metadata, captured, packet


def test_forecast_and_score_open_disjoint_roles_and_share_exact_outcome_support(prices, monkeypatch, tmp_path):
    refs, metadata, captured, packet = _bindings(prices)
    forecast_inputs = {key: refs[key] for key in work.FORECAST_INPUTS}
    score_inputs = {"native_close": refs["native_close"]}
    calls = []

    def decode(ref, headers, keys):
        if ref == refs["later_capture"]:
            assert headers == metadata["capture_headers"] and tuple(keys) == work.CAPTURE_KEYS
            calls.append("capture")
            return captured
        assert ref == refs["causal_packet"]
        assert headers == metadata["causal_headers"] and tuple(keys) == persistence.PROJECTED_KEYS
        calls.append("causal")
        return packet

    native = {"native_close": refs["native_close"]}

    def read_raw(ref, prepared, *, through_ns):
        assert ref == refs["native_close"] and prepared == native
        assert through_ns == prices.clock[-1] < later.UPPER_NS
        assert calls == ["capture", "causal"]
        calls.append("native")
        return prices.clock, prices.source, prices.price, {"through_ns": through_ns}

    def forbidden_fit(*_args, **_kwargs):
        pytest.fail("Later forecast or score attempted to fit")

    monkeypatch.setattr(work, "ROWS", len(prices.issue))
    monkeypatch.setattr(work, "WIDTH", captured["hidden"].shape[1])
    monkeypatch.setattr(work.causal, "native_metadata", lambda doc: native)
    monkeypatch.setattr(work.causal, "load_v3_close", read_raw)
    monkeypatch.setattr(work, "decode_selected", decode)
    monkeypatch.setattr(work.readout.residual, "_fit", forbidden_fit)
    monkeypatch.setattr(persistence, "fit_price_persistence", forbidden_fit)

    work.prepare(refs, metadata)
    with pytest.raises(ValueError, match="LATER_SCORE_FORECAST_ROLES"):
        work.forecast(refs, metadata)
    assert calls == []

    forecast = work.forecast(forecast_inputs, metadata)
    nonzero = captured[scores.NONZERO][:, work.LEAD_COLUMNS]
    assert nonzero.flags.f_contiguous and not nonzero.flags.c_contiguous
    artifact = _publish_direction_path_npz(tmp_path, "FORECAST.npz", forecast)
    assert artifact["array_headers"] == _headers(forecast)
    with np.load(tmp_path / "FORECAST.npz", allow_pickle=False) as archive:
        forecast = {key: archive[key] for key in archive.files}
    assert calls == ["capture", "causal"]
    np.testing.assert_array_equal(forecast[scores.NONZERO].view(np.uint32), nonzero.view(np.uint32))
    unknown = packet["backward_side"] == persistence.UNKNOWN
    assert unknown.any()
    np.testing.assert_array_equal(forecast["persistence_up_logit"][unknown],
                                  forecast["same_nonzero_prior_up_logit"][unknown])

    with pytest.raises(ValueError, match="LATER_SCORE_OUTCOME_ROLES"):
        work.score(refs, metadata, forecast)
    wrong_rows = {**forecast, "source_rows": forecast["source_rows"] + 1}
    with pytest.raises(ValueError, match="LATER_SCORE_EXACT_MATURE_AXIS"):
        work.score(score_inputs, metadata, wrong_rows)
    wrong_offsets = {**forecast, "persistence_up_logit": forecast["persistence_up_logit"] + np.float32(1)}
    with pytest.raises(ValueError, match="LATER_SCORE_SEALED_OFFSET_BITS"):
        work.score(score_inputs, metadata, wrong_offsets)
    assert calls == ["capture", "causal"]

    result = work.score(score_inputs, metadata, forecast)
    assert calls == ["capture", "causal", "native"]
    assert result["fit_calls"] == result["optimizer_updates"] == 0 and result["test_data_used"] is False
    assert result["axis_proof"] == metadata["capture_axis"]
    assert set(result["months"]) == {f"2026-{month:02d}" for month in range(1, 6)}
    assert len(result["weeks"]) == 5

    arms = result["pooled"]
    assert set(arms) == {"original", "prior_readout", "offset_readout", "persistence", "same_nonzero_prior", "full_prior"}
    for arm in arms.values():
        assert (arm["known"], arm["unknown"]) == (15, 10)
        assert arm["actual_DOWN_ZERO_UP"] == [5, 5, 5]
        assert arm["comparable_pairs"] == 12
    assert arms["original"]["NLL"] == pytest.approx(5 * np.log(2) / 3)
    assert arms["original"]["Brier"] == pytest.approx((5 * .375 + 10 * .875) / 15)
