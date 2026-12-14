import copy
import json

import numpy as np
import pytest

from gx1.audit import native_m5_m15_quiet_offset_score_v1 as scorer
from tests.test_native_m5_m15_quiet_slope_score_v1 import _geometry, _slope_reports
from tests.test_native_m5_turn_quiet_readout_score_v1 import _case


def _fit():
    offsets, parent = _geometry()
    blend = {**copy.deepcopy(parent), "global_weight": 1.0, "band_ends": list(scorer.BAND_ENDS),
             "band_weights": [0.0, 0.25, 0.5, 0.75, 1.0]}
    return offsets, parent, blend


def test_blend_matches_all_slope_archive_and_native_band_geometry(monkeypatch):
    labels, reference, eta = _case()
    monkeypatch.setattr(scorer.score.prior, "CHUNK", 2)
    offsets, parent, blend = _fit()
    tilt = eta["quiet"][:, scorer.TF_INDEX]
    old = scorer.score_scope(labels, reference, tilt, offsets, slope_fit=parent)
    new = scorer.score_scope(labels, reference, tilt, offsets, slope_fit=parent, blend_fit=blend)
    assert scorer.verify_slope_archived(new, old) == 12418
    quiet = new["QUIET"]
    assert len(quiet["by_lead_minutes"]) == 288
    for cell in quiet["by_lead_minutes"].values():
        assert cell["arms"]["global_blend"] == cell["arms"]["slope_native"]
    assert quiet["by_lead_minutes"]["5"]["arms"]["band_blend"] == (
        quiet["by_lead_minutes"]["5"]["arms"]["slope_own_state"])
    assert quiet["by_lead_minutes"]["1440"]["arms"]["band_blend"] == (
        quiet["by_lead_minutes"]["1440"]["arms"]["slope_native"])
    native = quiet["native_query"]
    assert native["by_issue_mode"]["UNKNOWN"]["support"]["known_count"] == 1

    h, tf = scorer.NATIVE, scorer.TF_INDEX
    states = scorer.score.prior.own_state(labels, tf)
    base = np.asarray(reference["quiet"]["by_state"]["logit"])[tf, states, h]
    anchor = parent["anchors"][h]
    z0 = parent["slopes"]["own_state"] * (base + offsets["own_state"][h] - anchor) + anchor
    z1 = parent["slopes"]["native"] * (base + tilt + offsets["native"][h] - anchor) + anchor
    known = labels["state_activity_known"][:, tf, h]
    quiet_label = ~labels["state_activity"][:, tf, h]
    z = z0 + 0.25 * (z1 - z0)
    expected = scorer.score.existing._binary(z[known], quiet_label[known])
    assert all(native["arms"]["band_blend"][key] == value for key, value in expected.items())
    json.dumps(new, allow_nan=False)


def test_endpoint_reproduces_exact_parent_even_when_difference_loses_precision():
    state = np.array([[-1e16, 2.0, 5.0]], dtype=np.float64)
    native = np.array([[1.0, 4.0, 9.0]], dtype=np.float64)
    delta = native - state
    assert state[0, 0] + delta[0, 0] != native[0, 0]
    assert scorer._blend_logits(state, native, delta, 1.0) is native
    assert scorer._blend_logits(state, native, delta, 0.0) is state
    actual = scorer._blend_logits(state, native, delta, np.array([1.0, 0.0, 0.25]))
    np.testing.assert_array_equal(actual, np.array([[1.0, 2.0, 6.0]]))


def test_blend_requires_exact_frozen_parent_and_native_bands():
    labels, reference, eta = _case()
    tilt = eta["quiet"][:, scorer.TF_INDEX]
    offsets, parent, blend = _fit()
    with pytest.raises(ValueError, match="EXACT_BLEND_SLOPE_PARENT"):
        scorer.score_scope(labels, reference, tilt, offsets, blend_fit=blend)
    changed = copy.deepcopy(blend)
    changed["slopes"]["native"] += 0.1
    with pytest.raises(ValueError, match="EXACT_BLEND_SLOPE_PARENT"):
        scorer.score_scope(labels, reference, tilt, offsets, slope_fit=parent, blend_fit=changed)
    changed = copy.deepcopy(blend)
    changed["band_ends"][2] = 55
    with pytest.raises(ValueError, match="EXACT_NATIVE_BLEND_BANDS"):
        scorer.score_scope(labels, reference, tilt, offsets, slope_fit=parent, blend_fit=changed)
    blend["band_weights"][1] = 1.001
    with pytest.raises(ValueError, match="EXACT_CONVEX_BLEND_WEIGHTS"):
        scorer.score_scope(labels, reference, tilt, offsets, slope_fit=parent, blend_fit=blend)


def _gate_reports(gains):
    months, pooled = _slope_reports([0.08] * 5)
    for report, gain in (*zip(months.values(), gains), (pooled, np.mean(gains))):
        groups = [report["QUIET"][scope] for scope in scorer.SCOPES]
        groups.extend(report["QUIET"]["native_query"]["by_issue_mode"].values())
        for group in groups:
            n = group["support"]["known_count"]
            for arm, cost in (("global_blend", 0.31), ("band_blend", 0.4 - gain)):
                value = copy.deepcopy(group["arms"]["slope_native"])
                value.update(NLL=cost, Brier=cost / 2, NLL_sum=n * cost, Brier_sum=n * cost / 2)
                group["arms"][arm] = value
    return months, pooled


def test_band_gate_requires_both_parent_and_global_improvement_at_both_scopes():
    months, pooled = _gate_reports([0.13, 0.13, 0.13, 0.09, 0.09])
    result = scorer.blend_development_gate(months, pooled)
    assert result["qualified"]
    assert result["proper"]["native_query"]["global_blend"]["months_passed"] == 3
    assert set(result["proper"]["pooled"]) == {*scorer.ALL_SLOPE_ARMS, "global_blend"}
    assert set(result["rank"]["DOWN"]) == {"prefix_prior", "own_state", "slope_own_state"}

    for report in (*months.values(), pooled):
        native = report["QUIET"]["native_query"]
        native["arms"]["band_blend"] = copy.deepcopy(native["arms"]["global_blend"])
    result = scorer.blend_development_gate(months, pooled)
    tied = result["proper"]["native_query"]["global_blend"]
    assert not tied["pooled"]["pass"] and tied["months_passed"] == 0
    assert tied["pooled"]["gain"] == {"NLL": 0.0, "Brier": 0.0}
    assert not result["qualified"]
