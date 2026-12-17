import numpy as np
import pytest

from gx1.audit import native_m5_untouched_oanda_side_score_v1 as trial


START = int(np.datetime64("2027-10-01", "ns").astype(np.int64))
END = int(np.datetime64("2027-11-01", "ns").astype(np.int64))


def packets():
    issue = START + np.arange(5, dtype=np.int64) * trial.TICK_NS
    rows = np.arange(10, 15, dtype=np.int64)
    shape = (len(issue), len(trial.TIMEFRAMES))
    sides = np.tile(np.array([-9, 2, -9, -2, 9], dtype=np.float32)[:, None], (1, shape[1]))
    past_state = np.zeros(shape, dtype=np.int8)
    past_state[1] = trial.STATE_ORDER.index("UP")
    past_state[3] = trial.STATE_ORDER.index("DOWN")
    issued = {"issue_ns": issue, "source_rows": rows, "side_logits": sides,
              "past_state": past_state,
              "past_state_available_ns": np.where(past_state != 0, issue[:, None], -1)}
    group = START + trial.TICK_NS * np.array([10, 10, 10, 20, 20], dtype=np.int64)
    starts = np.broadcast_to(group[:, None], shape)
    known = np.tile(np.array([False, True, True, True, True])[:, None], (1, shape[1]))
    up = np.tile(np.array([False, True, True, False, False])[:, None], (1, shape[1]))
    known[:, -1] = up[:, -1] = False
    outcomes = {"issue_ns": issue.copy(), "source_rows": rows.copy(), "target_start_ns": starts,
                "validity_ns": starts + trial.TICK_NS, "activity": known, "side_up": up,
                "A": np.ones(shape, dtype=bool), "C": known, "S": known}
    rates = {state: {"P_UP": 0.5} for state in trial.STATE_ORDER}
    rates["UP"], rates["DOWN"] = {"P_UP": 0.8}, {"P_UP": 0.2}
    fits = {"FIT_exclusive_cutoff_ns": START - trial.TICK_NS,
            "table": {tf: {"P_UP": 0.5, "state_rates": rates} for tf in trial.TIMEFRAMES}}
    return issued, fits, outcomes


def score(issued, fits, load):
    return trial.score_month(issued, fits, start_ns=START, end_ns=END,
                             maturity_cutoff_ns=END + trial.TICK_NS, load_outcomes=load)


def test_frozen_three_arms_use_earliest_certified_issue_per_whole_bar():
    issued, fits, outcomes = packets()

    def load():
        # Targets are loaded only after the model and both reference arms are frozen.
        issued["side_logits"][:] = 0
        fits["table"]["M5"]["state_rates"]["UP"]["P_UP"] = 0.1
        return outcomes

    report = score(issued, fits, load)
    m5 = report["per_TF"]["M5"]
    cells = m5["scores"]
    assert m5["physical_target_bars"] == 2
    assert m5["certified_issues"] == 4
    assert m5["quiet_issues"] == 1
    assert m5["matched_axes"]["source_rows_sha256"] == trial.digest(np.array([11, 13], dtype=np.int64))
    assert set(cells) == {"candidate", "prior", "causal_persistence"}
    assert all(cell["known_count"] == 2 for cell in cells.values())
    assert cells["candidate"]["AUC"] == cells["causal_persistence"]["AUC"] == 1
    assert cells["candidate"]["recall_positive"] == cells["candidate"]["recall_negative"] == 1
    assert cells["prior"]["Brier_mean"] == 0.25
    assert cells["causal_persistence"]["Brier_mean"] == pytest.approx(0.04)
    assert report["per_TF"]["D1"]["scores"]["candidate"]["AUC"] is None
    assert report["per_TF"]["D1"]["physical_target_bars"] == 0


def test_rejects_future_reference_state_before_opening_outcomes():
    issued, fits, _ = packets()
    issued["past_state_available_ns"][1, 0] += trial.TICK_NS
    with pytest.raises(ValueError, match="CAUSAL_FORECAST_INPUTS"):
        score(issued, fits, lambda: pytest.fail("Outcomes opened before causal proof."))


@pytest.mark.parametrize("failure", ("OUTCOME_JOIN", "OUTCOME_MATURITY", "CERTIFIED_MASKS"))
def test_rejects_wrong_axes_immature_or_uncertified_outcomes(failure):
    issued, fits, outcomes = packets()
    if failure == "OUTCOME_JOIN":
        outcomes["source_rows"] = outcomes["source_rows"] + 1
    elif failure == "OUTCOME_MATURITY":
        outcomes["validity_ns"] = np.full((5, 5), END + trial.TICK_NS, dtype=np.int64)
    else:
        outcomes["C"] = np.zeros((5, 5), dtype=bool)
    with pytest.raises(ValueError, match=failure):
        score(issued, fits, lambda: outcomes)


def test_reads_only_the_registered_forecast_before_loading_labels(tmp_path):
    from gx1.audit.native_m5_full_direction_study_v1 import _publish_direction_path_npz

    issued, fits, outcomes = packets()
    forecast = _publish_direction_path_npz(tmp_path, "FROZEN_OANDA_FORECAST.npz", issued)
    options = dict(fits=fits, start_ns=START, end_ns=END, maturity_cutoff_ns=END + trial.TICK_NS)
    expected_ref = forecast["arrays"]
    report = trial.score_archive(forecast, expected_ref=expected_ref, **options, load_outcomes=lambda: outcomes)
    assert report["per_TF"]["M5"]["scores"]["candidate"]["known_count"] == 2
    wrong_ref = {**expected_ref, "sha256": "0" * 64}
    with pytest.raises(ValueError, match="INDEPENDENT_FORECAST_REFERENCE"):
        trial.score_archive(forecast, expected_ref=wrong_ref, **options,
                            load_outcomes=lambda: pytest.fail("Outcomes opened after reference mismatch."))
