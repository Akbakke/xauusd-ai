import json

import numpy as np
import pytest

from gx1.audit import native_m5_turn_quiet_m15_vintage_score_v1 as vintage
from gx1.audit import native_m5_turn_quiet_readout_score_v1 as score


def _fixture():
    n = 8
    tick = score.prior.TICK_NS
    start = int(np.datetime64("2026-01-05", "ns").astype(np.int64))
    issue = start + tick * np.arange(n, dtype=np.int64)
    labels = {key: np.zeros(score.targets._direction_path_shape(key, n), score.targets.DIRECTION_PATH_ARRAY_DTYPES[key])
              for key in score.SCORE_KEYS}
    labels["issue_ns"] = issue
    labels["source_rows"] = np.arange(100, 100 + n, dtype=np.int64)
    labels["endpoint_source_rows"][:] = labels["source_rows"][:, None] + np.arange(1, len(score.HORIZONS) + 1)
    labels["current_activity_known"][:] = True
    labels["current_activity"][:7] = True
    labels["current_direction_known"][:6] = True
    labels["current_up"][:3] = True
    labels["issue_direction_known"][:] = labels["current_direction_known"]
    labels["risk_known_through_ns"][:] = np.where(labels["issue_direction_known"],
                                                  issue[:, None] + score.LEADS_NS[-1], -1)
    labels["risk_known_through_ns"][0] = issue[0] + tick
    labels["risk_known_through_ns"][1] = issue[1] + tick
    labels["first_event_time_ns"][:] = -1
    labels["first_event_source_rows"][:] = -1
    for row, step in ((0, 1), (2, 4), (5, 2)):
        labels["first_event_observed"][row] = True
        labels["first_event_time_ns"][row] = issue[row] + step * tick
        labels["first_event_source_rows"][row] = labels["source_rows"][row] + step
        labels["first_event_id"][row] = f"event_{row}".encode()
    labels["state_activity_known"][:] = True
    labels["state_activity"][1::2] = True
    labels["state_activity_known"][-1, :, vintage.NATIVE] = False
    labels["state_activity"][-1, :, vintage.NATIVE] = False
    labels["endpoint_source_rows"][-1, vintage.NATIVE] = -1

    grid = (len(score.TIMEFRAMES), len(score.HORIZONS))
    shape = (grid[0], len(score.prior.STATE_AXIS), grid[1])
    state = 0.2 * np.arange(shape[1])[None, :, None]

    def plane(prefix, own):
        return {"global": {"logit": np.full(grid, prefix)},
                "by_state": {"logit": np.broadcast_to(own + state, shape).copy()}}

    def fit(year, offset):
        rows, cutoff = vintage.FIT_ROWS[year], vintage.CUTOFFS[year]
        reference = {
            "timeframes": score.TIMEFRAMES, "horizons_minutes": score.HORIZONS, "state_axis": score.prior.STATE_AXIS,
            "fit_axis": {"common_mature_issue_rows": rows, "fit_cutoff_ns": cutoff,
                         "last_target_maturity_ns": cutoff - tick},
            "turn_hazard": plane(-4.5 + offset, -4.6 + offset),
            "quiet": plane(-2.0 + offset, -2.1 + offset),
        }
        certificate = {head: {"M15": {"converged": True, "supported": True}} for head in vintage.HEADS.values()}
        return {"reference": reference, "fit": {"prefix": {"rows": rows}, "fit": {"heads": certificate}},
                "fit_rows": rows, "cutoff_ns": cutoff}

    cells = {"2024": fit("2024", -0.3), "2025": fit("2025", 0.2)}
    eta = {"2024": {"turn_hazard": np.array([0.1, 0.2, 0.3, 0.0, -0.5, -0.6, 11.0, 12.0]),
                    "quiet": np.array([0.2, 0.3, 0.5, 0.0, -0.4, -0.7, -1.0, 2.0])},
           "2025": {"turn_hazard": np.array([0.9, 0.2, 0.0, -0.2, 0.1, 0.4, 9.0, 5.0]),
                    "quiet": np.array([0.5, 0.2, 0.9, 0.0, -0.3, -0.5, 0.3, 0.1])}}
    return labels, cells, eta


def test_crossed_latest_archived_parity_and_both_start_direction_masks():
    labels, cells, eta = _fixture()
    new = vintage.score_month(labels, cells, eta)
    expanded = {key: np.repeat(value[:, None], len(score.TIMEFRAMES), axis=1) for key, value in eta["2025"].items()}
    old = score.score_targets(labels, cells["2025"]["reference"], expanded)
    assert vintage.verify_archived(new, old) == 3528
    json.dumps(new, allow_nan=False)
    heads = new["timeframes"]["M15"]
    assert new["month"] == "2026-01"
    turn = heads["first_turn"]["native_query"]
    assert turn["support"] == {"known_count": 5, "unknown_count": 3, "positive_count": 2, "negative_count": 3,
                               "unknown_issue_mode_count": 2, "right_censored_count": 1}
    assert all(turn["by_issue_mode"][side]["arms"]["ref_2025_residual_2025"]["AUC"] is not None
               for side in ("UP", "DOWN"))
    assert turn["by_issue_mode"]["UNKNOWN"]["support"]["known_count"] == 0
    assert all(value["probability_sum"] is None for value in turn["by_issue_mode"]["UNKNOWN"]["arms"].values())
    quiet = heads["QUIET"]["native_query"]
    assert quiet["by_issue_mode"]["UNKNOWN"]["support"]["known_count"] == 1
    assert quiet["by_issue_mode"]["UNKNOWN"]["arms"]["ref_2024_residual_2025"]["probability_sum"] > 0.0
    old["timeframes"]["M15"]["QUIET"]["native_query"]["arms"]["candidate"]["AUC"] = -1.0
    with pytest.raises(ValueError, match="ARCHIVED_SCORE:QUIET:native"):
        vintage.verify_archived(new, old)


def test_all_crossed_full_leads_use_selected_reference_and_residual():
    labels, cells, eta = _fixture()
    actual = vintage.score_month(labels, cells, eta)["timeframes"]["M15"]
    tf = vintage.TF_INDEX
    states = score.prior.own_state(labels, tf)
    issue = labels["issue_ns"]
    mode, observed, event, _, through = score._event_vector(labels, tf, issue)
    turn_known, hit = score._first_turn_known(issue[:, None], score.LEADS_NS, mode[:, None],
                                              observed[:, None], event[:, None], through[:, None])
    for arm, (ref, residual) in vintage.CROSS.items():
        table = cells[ref]["reference"]
        hazard = table["turn_hazard"]["by_state"]["logit"][tf]
        q_logit = table["quiet"]["by_state"]["logit"][tf][states] + eta[residual]["quiet"][:, None]
        turn_logit = score.loss.turn_curve_logits(eta[residual]["turn_hazard"], states, hazard)
        for head, (z, known, y) in (
            ("first_turn", (turn_logit, turn_known, hit)),
            ("QUIET", (q_logit, labels["state_activity_known"][:, tf], ~labels["state_activity"][:, tf])),
        ):
            expected = score.existing._binary(z[known], y[known])
            got = actual[head]["pooled"]["arms"][arm]
            for key in ("NLL_sum", "Brier_sum"):
                assert got[key] == pytest.approx(expected[key])
            p_sum = np.exp(-np.logaddexp(0.0, -z[known])).sum()
            assert got["probability_sum"] == pytest.approx(p_sum)
            assert got["mean_probability"] == pytest.approx(p_sum / known.sum())


def test_vintage_cutoff_and_calendar_maturity_fail_closed():
    labels, cells, eta = _fixture()
    with pytest.raises(ValueError, match="EXACT_FROZEN_PREFIX:2024"):
        vintage.score_month(labels, {k: cells[v] for k, v in zip(vintage.VINTAGES, reversed(vintage.VINTAGES))}, eta)
    labels["issue_ns"][-1] = int(np.datetime64("2026-01-31", "ns").astype(np.int64))
    with pytest.raises(ValueError, match="SINGLE_MATURE_MONTH"):
        vintage.score_month(labels, cells, eta)
