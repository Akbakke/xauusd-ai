import copy
import json

import numpy as np
import pytest

from gx1.audit import native_m5_m15_turn_hazard_level_score_v1 as replay
from gx1.audit import native_m5_turn_quiet_readout_score_v1 as original
from tests.test_native_m5_turn_quiet_readout_score_v1 import TICK, _case


def _shifts():
    return {"own_state": {"shared": 0.1, "UP": 0.2, "DOWN": -0.1},
            "native": {"shared": 0.4, "UP": 0.7, "DOWN": -0.5}}


def test_archive_parity_shared_support_and_side_shift(monkeypatch):
    labels, reference, eta = _case()
    monkeypatch.setattr(original.prior, "CHUNK", 2)
    shifts = _shifts()
    archived = original.score_targets(labels, reference, eta)["timeframes"]["M15"]["first_turn"]
    tilt = eta["turn_hazard"][:, replay.TF_INDEX]
    compact = {key: labels[key] for key in replay.SCORE_KEYS}
    report = replay.score_scope(compact, reference, tilt, shifts)
    assert replay.verify_archived(report, archived) == 1761
    native = report["first_turn"]["native_query"]
    assert native["support"]["right_censored_count"] == 1
    assert native["by_issue_mode"]["UNKNOWN"]["support"]["known_count"] == 0
    assert native["by_issue_mode"]["UNKNOWN"]["support"]["unknown_count"] == 1
    assert native["by_issue_mode"]["UNKNOWN"]["arms"]["side_native"]["AUC"] is None

    tf = replay.TF_INDEX
    issue = labels["issue_ns"]
    mode = labels["issue_direction_known"][:, tf]
    up = labels["current_up"][:, tf]
    codes = original.prior.own_state(labels, tf)
    table = np.asarray(reference["turn_hazard"]["by_state"]["logit"])[tf]
    adjusted = tilt + np.where(mode, np.where(up, 0.7, -0.5), 0.0)
    z = original.loss.turn_curve_logits(adjusted, codes, table)[:, replay.NATIVE]
    known = np.array([True, True, False, True, False, True, True])
    hit = np.array([True, True, False, False, False, False, True])
    expected = original.existing._binary(z[known], hit[known])
    assert native["arms"]["side_native"] == expected
    shared, by_side = replay._shift_vectors(shifts, mode, up)
    assert all(z[~mode].tolist() == [0.0] for z in (*shared.values(), *by_side.values()))
    assert report["first_turn"]["by_lead_minutes"]["1440"]["support"]["positive_count"] == 3
    assert issue[2] + original.LEADS_NS[-1] > labels["risk_known_through_ns"][2, tf]
    json.dumps(report, allow_nan=False)


def test_original_archive_rejects_existing_start_mode_rank_drift():
    labels, reference, eta = _case()
    archived = original.score_targets(labels, reference, eta)["timeframes"]["M15"]["first_turn"]
    result = replay.score_scope(labels, reference, eta["turn_hazard"][:, replay.TF_INDEX], _shifts())
    archived["native_query"]["by_issue_mode"]["UP"]["arms"]["candidate"]["negative_AP"] = -1
    with pytest.raises(ValueError, match="ARCHIVED_NATIVE_RANK:UP"):
        replay.verify_archived(result, archived)


def test_historical_fold_allows_mature_rows_across_calendar_months():
    labels, reference, eta = _case()
    start = int(np.datetime64("2025-01-31T23:55", "ns").astype(np.int64))
    delta = start - labels["issue_ns"][0]
    labels["issue_ns"] = labels["issue_ns"] + delta
    labels["first_event_time_ns"][labels["first_event_observed"]] += delta
    labels["risk_known_through_ns"][labels["issue_direction_known"]] += delta
    reference["fit_axis"] = {"last_target_maturity_ns": start - 2 * TICK, "fit_cutoff_ns": start - TICK}
    tilt = eta["turn_hazard"][:, replay.TF_INDEX]
    assert replay.score_scope(labels, reference, tilt, _shifts())["rows"] == 7
    invalid = _shifts()
    invalid["native"]["shared"] = float("inf")
    with pytest.raises(ValueError, match="EXACT_FINITE_SHARED_AND_SIDE_SHIFTS"):
        replay.score_scope(labels, reference, tilt, invalid)


def _entry(n, unknown, gain, *, full_support=False):
    support = {"known_count": n, "positive_count": n // 2,
               "negative_count": n // 2, "unknown_count": unknown}
    if full_support:
        support.update(unknown_issue_mode_count=unknown, right_censored_count=0)
    arms = {}
    for arm in replay.ARMS:
        loss = 0.4 - gain if arm == "side_native" else 0.4
        rank = 0.7 if arm == "side_native" else 0.5
        arms[arm] = {"NLL": loss if n else None, "Brier": loss / 2 if n else None,
                     "NLL_sum": n * loss if n else None, "Brier_sum": n * loss / 2 if n else None,
                     "AUC": rank if n else None, "positive_AP": rank if n else None,
                     "negative_AP": rank if n else None}
    return {"support": support, "arms": arms}


def _turn(scale, gain):
    turn = {"pooled": _entry(80 * scale, 10 * scale, gain, full_support=True),
            "native_query": _entry(8 * scale, scale, gain, full_support=True)}
    turn["native_query"]["by_issue_mode"] = {side: _entry(4 * scale, 0, gain) for side in ("UP", "DOWN")}
    turn["native_query"]["by_issue_mode"]["UNKNOWN"] = _entry(0, scale, gain)
    return turn


def _reports(gains):
    months = {}
    for month, gain in zip(replay.MONTHS, gains):
        day = int(np.datetime64(month + "-02", "ns").astype(np.int64))
        months[month] = {"rows": 9, "first_issue_ns": day, "last_issue_ns": day + 8 * TICK,
                         "first_turn": _turn(1, gain)}
    combined = {"rows": 45, "first_issue_ns": months[replay.MONTHS[0]]["first_issue_ns"],
                "last_issue_ns": months[replay.MONTHS[-1]]["last_issue_ns"],
                "first_turn": _turn(5, np.mean(gains))}
    return months, combined


def test_gate_needs_both_side_proper_and_rank_advantage_and_three_months():
    months, pooled = _reports([0.1, 0.1, 0.1, -0.01, -0.01])
    gate = replay.development_gate(months, pooled)
    assert gate["qualified"]
    assert gate["proper"]["pooled"]["shared_native"]["months_passed"] == 3
    assert set(gate["native_proper"]["UP"]) == set(replay.NATIVE_REFS)

    bad = copy.deepcopy(pooled)
    side = bad["first_turn"]["native_query"]["by_issue_mode"]["DOWN"]["arms"]
    side["side_native"]["NLL"] = side["side_own_state"]["NLL"]
    result = replay.development_gate(months, bad)
    assert not result["proper_pass"] and result["rank_pass"] and not result["qualified"]
    bad = copy.deepcopy(pooled)
    side = bad["first_turn"]["native_query"]["by_issue_mode"]["UP"]["arms"]
    side["side_native"]["positive_AP"] = side["prefix_prior"]["positive_AP"]
    result = replay.development_gate(months, bad)
    assert result["proper_pass"] and not result["rank_pass"] and not result["qualified"]

    months, pooled = _reports([0.2, 0.2, -0.01, -0.01, -0.01])
    result = replay.development_gate(months, pooled)
    assert result["proper"]["native_query"]["native"]["pooled"]["pass"]
    assert result["proper"]["native_query"]["native"]["months_passed"] == 2
    assert not result["qualified"]


def test_pooled_unknown_support_is_matched():
    months, pooled = _reports([0.1] * 5)
    unknown = pooled["first_turn"]["native_query"]["by_issue_mode"]["UNKNOWN"]["support"]
    unknown["unknown_count"] -= 1
    with pytest.raises(ValueError, match="EXACT_POOLED_SUPPORT:UNKNOWN"):
        replay.development_gate(months, pooled)
