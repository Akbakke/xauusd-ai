import copy
import json

import numpy as np
import pytest

from gx1.audit import native_m5_m15_quiet_offset_score_v1 as scorer
from tests.test_native_m5_m15_quiet_offset_score_v1 import _reports
from tests.test_native_m5_turn_quiet_readout_score_v1 import _case


def _geometry():
    offsets = {"own_state": np.linspace(-0.5, 0.5, 288).tolist(),
               "native": np.full(288, -0.2).tolist()}
    pos, neg = [3] * 288, [5] * 288
    anchors = (np.log(np.asarray(pos, dtype=np.float64) + 1.0)
               - np.log(np.asarray(neg, dtype=np.float64) + 1.0))
    fit = {"anchors": anchors.tolist(), "offsets": copy.deepcopy(offsets),
           "support": {"positive": pos, "negative": neg},
           "slopes": {"own_state": 0.75, "native": 1.2}}
    return offsets, fit


def test_slope_replay_uses_anchored_affine_logits_and_leaves_old_arms_exact(monkeypatch):
    labels, reference, eta = _case()
    monkeypatch.setattr(scorer.score.prior, "CHUNK", 2)
    offsets, fit = _geometry()
    z_eta = eta["quiet"][:, scorer.TF_INDEX]
    base = scorer.score_scope(labels, reference, z_eta, offsets)
    crossed = scorer.score_scope(labels, reference, z_eta, offsets, slope_fit=fit)
    assert scorer.verify_offset_archived(crossed, base) == 8870
    assert scorer.verify_offset_archived(crossed, base["QUIET"]) == 8870
    old = base["QUIET"]["native_query"]
    native = crossed["QUIET"]["native_query"]
    assert set(native["arms"]) == set(scorer.ALL_SLOPE_ARMS)
    assert native["by_issue_mode"]["UNKNOWN"]["support"]["known_count"] == 1
    assert all(x["exact_rank_metrics"] for x in native["slope_rank_parity"].values())
    assert "slope_rank_parity" not in old

    states = scorer.score.prior.own_state(labels, scorer.TF_INDEX)
    h = scorer.NATIVE
    own = np.asarray(reference["quiet"]["by_state"]["logit"])[scorer.TF_INDEX, states, h]
    known = labels["state_activity_known"][:, scorer.TF_INDEX, h]
    y = ~labels["state_activity"][:, scorer.TF_INDEX, h]
    eta_arms = {"own_state": np.zeros_like(z_eta), "native": z_eta}
    for arm, tilt in eta_arms.items():
        z = own + tilt + offsets[arm][h]
        anchor = fit["anchors"][h]
        z = fit["slopes"][arm] * (z - anchor) + anchor
        exact = scorer.score.existing._binary(z[known], y[known])
        assert all(native["arms"]["slope_" + arm][key] == value for key, value in exact.items())
    json.dumps(crossed, allow_nan=False)


def test_slope_replay_requires_positive_slope_and_unchanged_inputs():
    labels, reference, eta = _case()
    z = eta["quiet"][:, scorer.TF_INDEX]
    offsets, fit = _geometry()
    fit["slopes"]["native"] = 0.0
    with pytest.raises(ValueError, match="POSITIVE_SLOPE"):
        scorer.score_scope(labels, reference, z, offsets, slope_fit=fit)
    offsets, fit = _geometry()
    fit["offsets"]["own_state"][0] += 1e-8
    with pytest.raises(ValueError, match="EXACT_FROZEN_OFFSET"):
        scorer.score_scope(labels, reference, z, offsets, slope_fit=fit)
    offsets, fit = _geometry()
    fit["anchors"][0] += 1e-8
    with pytest.raises(ValueError, match="EXACT_SLOPE_ANCHORS"):
        scorer.score_scope(labels, reference, z, offsets, slope_fit=fit)


def test_old_offset_archive_checks_probability_and_start_side_rank():
    labels, reference, eta = _case()
    offsets, fit = _geometry()
    z = eta["quiet"][:, scorer.TF_INDEX]
    archived = scorer.score_scope(labels, reference, z, offsets)
    crossed = scorer.score_scope(labels, reference, z, offsets, slope_fit=fit)
    mismatch = copy.deepcopy(archived)
    mismatch["QUIET"]["by_lead_minutes"]["1440"]["arms"]["offset_own_state"]["mean_probability"] += 0.01
    with pytest.raises(ValueError, match="ARCHIVED_OFFSET_PROPER:1440"):
        scorer.verify_offset_archived(crossed, mismatch)
    archived["QUIET"]["native_query"]["by_issue_mode"]["DOWN"]["arms"]["offset_native"]["negative_AP"] = -1
    with pytest.raises(ValueError, match="ARCHIVED_OFFSET_RANK:native_DOWN"):
        scorer.verify_offset_archived(crossed, archived)


def _slope_reports(gains):
    months, pooled = _reports([0.06] * 5)

    def add(group, gain):
        group["arms"]["slope_own_state"] = copy.deepcopy(group["arms"]["own_state"])
        value = copy.deepcopy(group["arms"]["offset_native"])
        n = group["support"]["known_count"]
        cost = 0.4 - gain
        value.update(NLL=cost, Brier=cost / 2, NLL_sum=n * cost, Brier_sum=n * cost / 2)
        group["arms"]["slope_native"] = value

    for report, gain in (*zip(months.values(), gains), (pooled, np.mean(gains))):
        for scope in scorer.SCOPES:
            entry = report["QUIET"][scope]
            add(entry, gain)
        for group in report["QUIET"]["native_query"]["by_issue_mode"].values():
            add(group, gain)
    return months, pooled


def test_slope_gate_checks_both_offset_arms_and_matched_slope_state():
    months, pooled = _slope_reports([0.12, 0.12, 0.12, 0.01, 0.01])
    decision = scorer.slope_development_gate(months, pooled)
    assert decision["qualified"]
    assert set(decision["proper"]["pooled"]) == {*scorer.ARMS, "slope_own_state"}
    assert decision["proper"]["native_query"]["offset_native"]["months_passed"] == 3
    pooled["QUIET"]["native_query"]["by_issue_mode"]["DOWN"]["arms"]["slope_own_state"]["negative_AP"] = 0.7
    blocked = scorer.slope_development_gate(months, pooled)
    assert blocked["proper_pass"] and not blocked["rank_pass"] and not blocked["qualified"]

    months, pooled = _slope_reports([0.15, 0.15, 0.02, 0.02, 0.02])
    decision = scorer.slope_development_gate(months, pooled)
    match = decision["proper"]["pooled"]["offset_native"]
    assert match["pooled"]["pass"] and match["months_passed"] == 2
    assert not decision["qualified"]
