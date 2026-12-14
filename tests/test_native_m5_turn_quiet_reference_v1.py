import json

import numpy as np
import pytest

from gx1.audit import native_m5_turn_quiet_reference_v1 as ref
from gx1.contracts import market_state_native_m5_targets_v1 as targets


CUTOFF = int(np.datetime64("2026-01-01", "ns").astype(np.int64))
TICK = targets.TICK_NS
ROWS = 9
MATURE = 7
LEADS = len(ref.HORIZONS)


def _truth():
    truth = {
        key: np.zeros(targets._direction_path_shape(key, ROWS), dtype=dtype)
        for key, dtype in targets.DIRECTION_PATH_ARRAY_DTYPES.items()
    }
    issue = CUTOFF - (LEADS - np.arange(-7, 2, dtype=np.int64)) * TICK
    truth["issue_ns"] = issue
    truth["source_rows"] = np.arange(12000, 12000 + ROWS, dtype=np.int64)
    truth["current_activity"][:] = np.array([1, 1, 0, 0, 1, 1, 0, 0, 1])[:, None]
    truth["current_activity_known"][:] = np.array([1, 1, 1, 0, 1, 1, 1, 1, 1])[:, None]
    truth["current_direction_known"][:] = np.array([1, 1, 1, 1, 0, 1, 1, 1, 1])[:, None]
    truth["current_up"][:] = np.array([1, 0, 1, 0, 0, 1, 0, 1, 1])[:, None]
    truth["issue_direction_known"] = truth["current_direction_known"].copy()
    truth["state_activity_known"][:, :, :6] = True
    truth["state_activity_known"][4, :, 5] = False
    truth["state_activity_known"][3, 2, 2] = False
    truth["state_activity"][:, :, :5] = truth["state_activity_known"][:, :, :5]
    truth["state_activity"][::2, :, ::2] = False
    truth["first_event_time_ns"].fill(-1)
    truth["first_event_source_rows"].fill(-1)
    for tf in range(len(ref.TIMEFRAMES)):
        through = np.array([5, 3, 6, 2, -1, 0, LEADS if tf == 0 else 9 + tf, 4, 10])
        seen = truth["first_event_observed"][:, tf]
        seen[[0, 2, 7]] = True
        event = issue[seen] + np.array([2, 5, 2]) * TICK
        truth["first_event_time_ns"][seen, tf] = event
        truth["first_event_source_rows"][seen, tf] = [14000, 14001, 14002]
        truth["first_event_id"][seen, tf] = b"event"
        truth["risk_known_through_ns"][:, tf] = np.where(through >= 0, issue + through * TICK, -1)
    cutoff_rows = truth["issue_ns"] + LEADS * TICK < CUTOFF
    assert np.flatnonzero(~cutoff_rows).tolist() == [7, 8]
    return truth


def test_compact_counts_match_exact_risk_grid_and_quiet_masks(monkeypatch):
    truth = _truth()
    monkeypatch.setattr(ref, "CHUNK", 2)
    fitted = ref.fit_reference(truth, CUTOFF)
    paired = targets.direction_path_hazard_truth(truth, slice(0, MATURE))
    for tf in range(len(ref.TIMEFRAMES)):
        code = ref.own_state(truth, tf)
        assert code.tolist() == [4, 3, 1, 0, 2, 4, 1, 1, 4]
        for label in range(len(ref.STATE_AXIS)):
            exact = code[:MATURE] == label
            for name, known, events in (
                ("turn_hazard", paired["hazard_risk"][:, tf], paired["hazard_event"][:, tf]),
                ("quiet", truth["state_activity_known"][:MATURE, tf],
                 truth["state_activity_known"][:MATURE, tf] & ~truth["state_activity"][:MATURE, tf]),
            ):
                table = fitted[name]["by_state"]
                assert table["known_counts"][tf][label] == known[exact].sum(axis=0).tolist()
                assert table["positive_counts"][tf][label] == events[exact].sum(axis=0).tolist()
    assert fitted["fit_axis"]["common_mature_issue_rows"] == MATURE
    assert fitted["fit_axis"]["common_immature_excluded_issue_rows"] == 2
    assert fitted["fit_axis"]["last_target_maturity_ns"] == CUTOFF - TICK
    assert fitted["fit_axis"]["issue_ns_sha256"] == ref.state_owner.digest(truth["issue_ns"][:MATURE])
    assert fitted["fit_axis"]["source_rows_sha256"] == ref.state_owner.digest(truth["source_rows"][:MATURE])
    assert fitted["native_fit_calls"] == 0 and fitted["test_data_used"] is False
    json.dumps(fitted, allow_nan=False)


def test_probabilities_use_supported_laplace_cells_and_explicit_global_fallback():
    fitted = ref.fit_reference(_truth(), CUTOFF)
    for head in ("turn_hazard", "quiet"):
        globally, conditional = (fitted[head][key] for key in ("global", "by_state"))
        counts = np.asarray(conditional["known_counts"])
        positives = np.asarray(conditional["positive_counts"])
        assert np.array_equal(counts.sum(1), globally["known_counts"])
        assert np.array_equal(positives.sum(1), globally["positive_counts"])
        global_p = (positives.sum(1) + 1) / (counts.sum(1) + 2)
        assert np.array_equal(global_p, globally["probability"])
        p = np.where(counts > 0, (positives + 1) / (counts + 2), global_p[:, None, :])
        assert np.array_equal(p, conditional["probability"])
        assert np.isfinite(conditional["logit"]).all()
        statuses = np.asarray(conditional["fit_status"])
        assert (statuses[counts > 0] == "FITTED").all()
        prefix_fallback = (counts == 0) & (counts.sum(1)[:, None, :] > 0)
        assert prefix_fallback.any()
        assert (statuses[prefix_fallback] == "PREFIX_GLOBAL_NO_STATE_SUPPORT").all()
        zero_global = counts.sum(1) == 0
        assert zero_global.any()
        assert (global_p[zero_global] == 0.5).all()
        assert (np.asarray(globally["fit_status"])[zero_global] == "UNFITTED_uniform_pseudocount_reference").all()


@pytest.mark.parametrize("defect,reason", [
    ("unobserved_activity", "ACTIVE_REQUIRES_OBSERVED_ENDPOINT_ACTIVITY"),
    ("event_after_censor", "EXACT_COMPACT_HAZARD_DOMAIN"),
    ("incorrect_issue_direction", "EXACT_ISSUE_DIRECTION_MASK"),
])
def test_rejects_noncanonical_label_semantics(defect, reason):
    truth = _truth()
    if defect == "unobserved_activity":
        truth["state_activity_known"][0, 0, 0] = False
        truth["state_activity"][0, 0, 0] = True
    elif defect == "event_after_censor":
        truth["risk_known_through_ns"][0, 0] = truth["issue_ns"][0] + TICK
    else:
        truth["issue_direction_known"][0, 0] = False
    with pytest.raises(ValueError, match=reason):
        ref.fit_reference(truth, CUTOFF)
