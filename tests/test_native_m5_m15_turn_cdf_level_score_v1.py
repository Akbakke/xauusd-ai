import copy
import json

import numpy as np
import pytest

from gx1.audit import native_m5_m15_turn_hazard_level_score_v1 as replay
from tests.test_native_m5_m15_turn_hazard_level_score_v1 import _reports, _shifts
from tests.test_native_m5_turn_quiet_readout_score_v1 import _case


def _cdf_shifts():
    return {"own_state": {"shared": -0.1, "UP": 0.1, "DOWN": -0.2},
            "native": {"shared": 0.2, "UP": 0.25, "DOWN": -0.3}}


def test_all_hazard_arms_preserved_and_cdf_side_uses_same_horizon_mask(monkeypatch):
    labels, reference, eta = _case()
    monkeypatch.setattr(replay.score.prior, "CHUNK", 2)
    tf = replay.TF_INDEX
    tilt = eta["turn_hazard"][:, tf]
    cdf = _cdf_shifts()
    old = replay.score_scope(labels, reference, tilt, _shifts())
    new = replay.score_scope(labels, reference, tilt, _shifts(), cdf_shifts=cdf)
    assert replay.verify_hazard_archived(new, old) == 8316
    assert replay.verify_hazard_archived(new, old["first_turn"]) == 8316
    turn = new["first_turn"]
    assert len(turn["by_lead_minutes"]) == 288
    assert set(turn["native_query"]["arms"]) == set(replay.ALL_CDF_ARMS)
    for lead, old_report in old["first_turn"]["by_lead_minutes"].items():
        assert all(turn["by_lead_minutes"][lead]["arms"][arm] == old_report["arms"][arm] for arm in replay.ARMS)
    unknown = turn["native_query"]["by_issue_mode"]["UNKNOWN"]
    assert unknown["support"]["unknown_count"] == 1
    assert unknown["arms"]["cdf_side_native"]["NLL"] is None

    codes = replay.score.prior.own_state(labels, tf)
    table = np.asarray(reference["turn_hazard"]["by_state"]["logit"])[tf]
    mode, up = labels["current_direction_known"][:, tf], labels["current_up"][:, tf]
    shifted = tilt + np.where(mode, np.where(up, cdf["native"]["UP"], cdf["native"]["DOWN"]), 0.0)
    native = replay.score.loss.turn_curve_logits(shifted, codes, table)[:, replay.NATIVE]
    known = np.array([True, True, False, True, False, True, True])
    hit = np.array([True, True, False, False, False, False, True])
    assert turn["native_query"]["arms"]["cdf_side_native"] == replay.score.existing._binary(native[known], hit[known])
    json.dumps(new, allow_nan=False)


def test_hazard_archive_rejects_brier_and_unknown_rank_changes():
    labels, reference, eta = _case()
    tilt = eta["turn_hazard"][:, replay.TF_INDEX]
    old = replay.score_scope(labels, reference, tilt, _shifts())
    new = replay.score_scope(labels, reference, tilt, _shifts(), cdf_shifts=_cdf_shifts())
    changed = copy.deepcopy(old)
    changed["first_turn"]["by_lead_minutes"]["1440"]["arms"]["shared_native"]["Brier"] += 0.01
    with pytest.raises(ValueError, match="ARCHIVED_HAZARD_PROPER:1440"):
        replay.verify_hazard_archived(new, changed)
    old["first_turn"]["native_query"]["by_issue_mode"]["UNKNOWN"]["arms"]["side_native"]["AUC"] = 0.5
    with pytest.raises(ValueError, match="ARCHIVED_HAZARD_RANK:native_UNKNOWN"):
        replay.verify_hazard_archived(new, old)


def test_cdf_shifts_require_both_exact_calibration_families():
    labels, reference, eta = _case()
    tilt = eta["turn_hazard"][:, replay.TF_INDEX]
    cdf = _cdf_shifts()
    cdf["native"]["DOWN"] = float("nan")
    with pytest.raises(ValueError, match="EXACT_FINITE_CDF_SHARED_AND_SIDE_SHIFTS"):
        replay.score_scope(labels, reference, tilt, _shifts(), cdf_shifts=cdf)


def _cdf_reports(gains):
    months, pooled = _reports([0.06] * 5)
    for report, gain in (*zip(months.values(), gains), (pooled, np.mean(gains))):
        turn = report["first_turn"]
        groups = [turn[scope] for scope in replay.SCOPES]
        groups.extend(turn["native_query"]["by_issue_mode"].values())
        for group in groups:
            n = group["support"]["known_count"]
            for arm, cost in (("cdf_shared_own_state", 0.38), ("cdf_shared_native", 0.33),
                              ("cdf_side_own_state", 0.32), ("cdf_side_native", 0.4 - gain)):
                base = "side_native" if arm == "cdf_side_native" else "side_own_state"
                value = copy.deepcopy(group["arms"][base])
                if n:
                    value.update(NLL=cost, Brier=cost / 2, NLL_sum=n * cost, Brier_sum=n * cost / 2)
                group["arms"][arm] = value
    return months, pooled


def test_cdf_gate_compares_all_hazard_arms_and_matched_cdf_at_both_scopes():
    months, pooled = _cdf_reports([0.16, 0.16, 0.16, 0.01, 0.01])
    decision = replay.cdf_development_gate(months, pooled)
    assert decision["qualified"]
    assert set(decision["proper"]["pooled"]) == {*replay.ARMS, "cdf_shared_native", "cdf_side_own_state"}
    assert decision["proper"]["native_query"]["cdf_side_own_state"]["months_passed"] == 3

    bad = copy.deepcopy(pooled)
    up = bad["first_turn"]["native_query"]["by_issue_mode"]["UP"]["arms"]
    up["cdf_side_native"]["AUC"] = up["cdf_side_own_state"]["AUC"]
    blocked = replay.cdf_development_gate(months, bad)
    assert blocked["proper_pass"] and not blocked["rank_pass"] and not blocked["qualified"]

    for report in (*months.values(), pooled):
        native = report["first_turn"]["native_query"]["arms"]
        native["cdf_side_native"] = copy.deepcopy(native["shared_native"])
    blocked = replay.cdf_development_gate(months, pooled)
    equal = blocked["proper"]["native_query"]["shared_native"]
    assert equal["pooled"]["gain"] == {"NLL": 0.0, "Brier": 0.0}
    assert equal["months_passed"] == 0 and not blocked["qualified"]
