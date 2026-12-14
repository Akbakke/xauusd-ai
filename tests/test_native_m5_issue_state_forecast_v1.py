from dataclasses import replace
import hashlib
from types import MappingProxyType

import numpy as np
import pytest

from gx1.audit import native_m5_frozen_turn_issue_predict_v1 as frozen
from gx1.audit import native_m5_prospective_turn_issue_v1 as forecast
from gx1.audit import native_m5_prospective_turn_score_v1 as scoring
from gx1.contracts import market_state_native_m5_issue_state_v1 as issue_state
from gx1.contracts import market_state_native_m5_targets_v1 as targets
from tests.test_native_m5_frozen_turn_issue_predict_v1 import _fixture


TICK = targets.TICK_NS
M15 = targets.TIMEFRAMES.index("M15")
CURRENT_FIELDS = ("current_activity", "current_activity_known", "current_up", "current_direction_known")
CURVE_FIELDS = ("logit", "probability", "own_state_logit", "own_state_probability",
                "prefix_prior_logit", "prefix_prior_probability")


def _observed_tapes(close, *, start="2026-01-05T22:00:00", wick=0.025):
    close = np.asarray(close, dtype=np.float64)
    opened = np.r_[close[0], close[:-1]]
    prices = np.column_stack((opened, np.maximum(opened, close) + wick, np.minimum(opened, close) - wick, close))
    clock = int(np.datetime64(start, "ns").astype(np.int64)) + np.arange(len(close), dtype=np.int64) * TICK
    source = {"path": "/synthetic/native-M5.npz", "sha256": hashlib.sha256(prices.tobytes()).hexdigest()}
    tape = targets.build_native_m5_targets(clock, prices, source_ref=source, cutoff_ns=int(clock[-1] + 2 * TICK))
    # Preserve raw row identities even when they are not prefix positions.
    tape = replace(tape, source_row=targets._owned(1000 + 2 * tape.source_row))
    state = targets.build_dynamic_transition_tape(
        tape, source_closure_contract=targets.dynamic_transition_contract()["closure_contract"], max_rows=len(close),
    )
    return tape, state


@pytest.fixture(scope="module")
def paths():
    # Long enough for the actual native D1 ATR and confirmed direction.
    rising = 2300.0 + 0.1 * np.arange(18 * 288)
    later = np.arange(1, 9, dtype=np.float64)
    return (
        _observed_tapes(rising),
        _observed_tapes(np.r_[rising, rising[-1] + 0.1 * later]),
        _observed_tapes(np.r_[rising, rising[-1] - 5.0 - later]),
    )


def _latest_args(tape, latent, fit_cell):
    return {"issue_ns": int(tape.issue_ns[-1]), "source_row": int(tape.source_row[-1]),
            "latent": latent, "fit_cell": fit_cell}


def test_latest_close_forecast_matches_current_state_when_future_outcome_changes(paths, monkeypatch):
    prefix, rising, reversing = paths
    axis = prefix[0].issue_ns[-1:]
    # Both continuations have an observable +15 outcome with opposite first-turn truth.
    no_turn = targets.gather_dynamic_transition(*rising, axis, fold_upper_ns=rising[0].cutoff_ns)
    turn = targets.gather_dynamic_transition(*reversing, axis, fold_upper_ns=reversing[0].cutoff_ns)
    assert no_turn["first_turn_known"][0, M15] and not no_turn["first_turn"][0, M15]
    assert turn["first_turn_known"][0, M15] and turn["first_turn"][0, M15]

    def forbid_future_or_load(*_args, **_kwargs):
        pytest.fail("Issue-time forecast crossed into target projection or artifact IO")

    monkeypatch.setattr(targets, "gather_dynamic_transition", forbid_future_or_load)
    monkeypatch.setattr(targets, "project_direction_path_targets", forbid_future_or_load)
    monkeypatch.setattr(np, "load", forbid_future_or_load)

    current = issue_state.gather_issue_current_state(*prefix, axis)
    assert set(current) == {"issue_ns", "source_rows", *CURRENT_FIELDS}
    assert all(current[key].shape == (1, len(targets.TIMEFRAMES)) for key in CURRENT_FIELDS)
    assert all(not value.flags.writeable for value in current.values())
    assert current["current_direction_known"].all() and current["current_up"].all()

    latent, fit_cell = _fixture()
    issued = forecast.forecast_issue(*prefix, **_latest_args(prefix[0], latent, fit_cell))
    assert issued["status"] == "OK" and issued["current_up"] is True
    assert issued["issue_ns"] == int(axis[0]) and issued["source_row"] == int(prefix[0].source_row[-1])
    assert issued["input_timeframes"] == targets.TIMEFRAMES
    for version in (rising, reversing):
        full_state = issue_state.gather_issue_current_state(*version, axis)
        for key, values in current.items():
            np.testing.assert_array_equal(values, full_state[key])
        code = frozen.score.prior.own_state(full_state, M15)[0]
        direct = frozen.forecast(latent, code, full_state["current_direction_known"][0, M15],
                                 full_state["current_up"][0, M15], fit_cell)
        assert issued["state_code"] == direct["state_code"]
        for key in CURVE_FIELDS:
            np.testing.assert_array_equal(issued[key], direct[key])


def test_two_later_outcomes_score_the_same_saved_issue_bytes(paths, monkeypatch):
    (tape, state), rising, reversing = paths
    latent, fit_cell = _fixture()
    issued = forecast.forecast_issue(tape, state, **_latest_args(tape, latent, fit_cell))
    packed = {
        "timeframe": issued["timeframe"],
        "arms": scoring.score.ARMS,
        "horizons_minutes": issued["horizons_minutes"],
        "issue_ns": np.array([issued["issue_ns"]], dtype=np.int64),
        "source_rows": np.array([issued["source_row"]], dtype=np.int64),
        "direction_known": np.array([issued["direction_known"]], dtype=np.bool_),
        "current_up": np.array([issued["current_up"]], dtype=np.bool_),
        "current_activity": np.array([issued["current_activity"]], dtype=np.bool_),
        "current_activity_known": np.array([issued["current_activity_known"]], dtype=np.bool_),
        "state_code": np.array([issued["state_code"]], dtype=np.int8),
        "logits": np.stack((issued["prefix_prior_logit"], issued["own_state_logit"], issued["logit"]))[:, None],
    }
    fields = {key: value.tobytes() for key, value in packed.items() if isinstance(value, np.ndarray)}
    lead_index = issued["horizons_minutes"].index(15)
    saved_logit = packed["logits"][packed["arms"].index("candidate"), 0, lead_index]

    def reject_recomputation(*_args, **_kwargs):
        pytest.fail("Matured scoring must use the saved issue-time curves")

    monkeypatch.setattr(frozen.loss, "turn_curve_logits", reject_recomputation)
    monkeypatch.setattr(np, "load", reject_recomputation)
    for version, positive in ((rising, False), (reversing, True)):
        later_tape, later_state = version
        labels = targets.project_direction_path_targets(
            later_tape, later_state, packed["issue_ns"], fold_upper_ns=later_tape.cutoff_ns,
        )
        report = scoring.score_issued(labels, packed)["native_query"]
        assert report["support"]["known_count"] == 1
        assert report["support"]["positive_count"] == int(positive)
        assert report["support"]["negative_count"] == int(not positive)
        assert report["arms"]["candidate"]["NLL"] == np.logaddexp(0.0, -saved_logit if positive else saved_logit)
        assert {key: packed[key].tobytes() for key in fields} == fields


def test_frozen_issue_uses_all_five_latent_streams(paths):
    tape, state = paths[0]
    latent, fit_cell = _fixture()
    original = forecast.forecast_issue(tape, state, **_latest_args(tape, latent, fit_cell))
    for index in range(len(targets.TIMEFRAMES)):
        changed = latent.copy()
        changed[0, index, 0] += np.float32(1.0)
        result = forecast.forecast_issue(tape, state, **_latest_args(tape, changed, fit_cell))
        assert result["eta"] != original["eta"] and not np.array_equal(result["logit"], original["logit"])
        assert result["state_code"] == original["state_code"]
        for key in ("own_state_logit", "own_state_probability", "prefix_prior_logit", "prefix_prior_probability"):
            np.testing.assert_array_equal(result[key], original[key])


def test_issue_fails_closed_on_unmatched_axis_and_future_close(paths):
    prefix, rising, _ = paths
    tape, state = prefix
    latent, fit_cell = _fixture()
    args = _latest_args(tape, latent, fit_cell)
    with pytest.raises(ValueError, match="EXACT_LATEST_CLOSE"):
        forecast.forecast_issue(*rising, **args)
    with pytest.raises(ValueError, match="EXACT_LATEST_CLOSE"):
        forecast.forecast_issue(tape, state, **{**args, "issue_ns": args["issue_ns"] + TICK})
    with pytest.raises(ValueError, match="SOURCE_ROW|EXACT_LATEST_CLOSE"):
        forecast.forecast_issue(tape, state, **{**args, "source_row": int(tape.source_row[-2])})
    with pytest.raises(ValueError, match="ISSUE_STATE_TAPE_IDENTITY"):
        forecast.forecast_issue(tape, rising[1], **args)


@pytest.mark.parametrize("field", ["atr_available_ns", "anchor_atr_available_ns"])
def test_issue_rejects_future_availability_even_on_other_timeframe(paths, field):
    tape, state = paths[0]
    latent, fit_cell = _fixture()
    args = _latest_args(tape, latent, fit_cell)
    future = state.arrays[field].copy()
    future[-1, targets.TIMEFRAMES.index("D1")] = args["issue_ns"] + TICK
    inconsistent = replace(state, arrays=MappingProxyType({**state.arrays, field: future}))
    with pytest.raises(ValueError, match="ISSUE_STATE_CAUSAL_AVAILABILITY"):
        forecast.forecast_issue(tape, inconsistent, **args)


@pytest.mark.parametrize(("field", "value", "error"), [
    ("activity_known", False, "ISSUE_STATE_ACTIVITY_MASK"),
    ("direction_known", False, "ISSUE_STATE_DIRECTION_MASK"),
    ("anchor_atr_available_ns", -1, "ISSUE_STATE_KNOWN_ANCHOR"),
])
def test_issue_rejects_inconsistent_causal_masks(paths, field, value, error):
    tape, state = paths[0]
    latent, fit_cell = _fixture()
    args = _latest_args(tape, latent, fit_cell)
    changed = state.arrays[field].copy()
    assert changed[-1, M15] != value
    changed[-1, M15] = value
    inconsistent = replace(state, arrays=MappingProxyType({**state.arrays, field: changed}))
    with pytest.raises(ValueError, match=error):
        forecast.forecast_issue(tape, inconsistent, **args)


def test_quiet_issue_with_unknown_direction_produces_no_curve():
    tape, state = _observed_tapes(np.full(10, 2300.0), wick=0.0)
    latent, _ = _fixture()
    issued = forecast.forecast_issue(tape, state, **_latest_args(tape, latent, None))
    assert issued["status"] == "UNKNOWN_START_DIRECTION"
    assert issued["state"] == "QUIET" and issued["current_activity_known"] is True
    assert issued["current_activity"] is issued["direction_known"] is issued["current_up"] is False
    assert all(issued[key] is None for key in ("eta", *CURVE_FIELDS))


def test_issue_requires_frozen_fit_to_precede_source_close():
    tape, state = _observed_tapes(np.full(10, 2300.0), start="2024-12-01T22:00:00", wick=0.0)
    latent, fit_cell = _fixture()
    with pytest.raises(ValueError, match="AFTER_FROZEN_FIT"):
        forecast.forecast_issue(tape, state, **_latest_args(tape, latent, fit_cell))
