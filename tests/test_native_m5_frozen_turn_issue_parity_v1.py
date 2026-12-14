import numpy as np
import pytest

from gx1.audit import native_m5_frozen_turn_issue_parity_v1 as parity


def _latent(value, rows=1):
    return np.full((rows, 5, 128), value, dtype=np.float32)


def _state(known):
    return {"state_code": 4 if known else 0, "direction_known": known, "current_up": known}


def _forecast(latent, _state, known, _up, _fit):
    score = float(latent[0, 0, 0])
    return {
        "status": "OK" if known else "UNKNOWN_START_DIRECTION",
        "eta": score if known else None,
        **{key: np.full(288, score, dtype=np.float64) if known else None for key in parity.CURVE_FIELDS},
    }


@pytest.mark.parametrize("slot", parity.WITNESS_SLOTS)
def test_only_selected_issue_enters_a_padded_packet(slot):
    raw = {
        "snap_x": np.arange(parity.BATCH * 2, dtype=np.float32).reshape(parity.BATCH, 2),
        "ctx_cat": np.arange(parity.BATCH, dtype=np.int64).reshape(parity.BATCH, 1),
    }
    single, padded = parity._only_issue(raw, slot)
    for key, original in raw.items():
        assert padded[key].shape == original.shape
        assert padded[key].dtype == original.dtype
        np.testing.assert_array_equal(single[key][0], original[slot])
        np.testing.assert_array_equal(padded[key], np.broadcast_to(single[key], original.shape))
        assert not np.shares_memory(padded[key], original)
    with pytest.raises(ValueError, match="EXACT_SOURCE_PACKET"):
        parity._only_issue(raw, 1)


def test_exact_b256_qualifies_independently_of_descriptive_b1_difference():
    archive = _latent(1)
    padded = _latent(1, parity.BATCH)
    different = np.nextafter(np.float32(1.0), np.float32(2.0))
    result = parity._compare_slot(127, archive, padded, padded.copy(), _latent(different),
                                  _state(True), {}, _forecast)
    assert result["causal_padded_row_exact"] is True
    assert result["padded_curve_vs_archive"]["bitwise_equal"] is True
    assert result["B1_latent_vs_archive_descriptive"]["bitwise_equal"] is False
    assert result["B1_curve_vs_archive_descriptive"]["fields"]["probability"]["max_abs"] == different - 1


def test_padded_mismatch_is_a_completed_nonqualifying_diagnostic():
    archive = _latent(0)
    padded = _latent(0, parity.BATCH)
    padded[0, 0, 0] = -0.0
    signed_zero = parity._compare_slot(0, archive, padded, padded.copy(), archive, _state(True), {}, _forecast)
    assert signed_zero["causal_padded_row_exact"] is False
    assert signed_zero["padded_latent_vs_archive"]["max_abs"] == 0
    repeated = padded.copy()
    repeated[-1, 0, 0] = 1
    changed_repeat = parity._compare_slot(0, padded[:1], padded, repeated, archive, _state(True), {}, _forecast)
    assert changed_repeat["causal_padded_row_exact"] is False
    assert changed_repeat["padded_repeat_latents"]["max_abs"] == 1


def test_unknown_start_keeps_latent_witness_and_no_curve():
    one = _latent(1)
    padded = _latent(1, parity.BATCH)
    result = parity._compare_slot(255, one, padded, padded.copy(), one, _state(False), {}, _forecast)
    assert result["causal_padded_row_exact"] is True
    assert result["forecast_status"] == "UNKNOWN_START_DIRECTION"
    assert result["padded_curve_vs_archive"] is result["B1_curve_vs_archive_descriptive"] is None
    assert all(key not in parity.STATE_KEYS for key in ("state_activity", "first_event_id", "risk_known_through_ns"))
